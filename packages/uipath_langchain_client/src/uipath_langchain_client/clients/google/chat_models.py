from collections.abc import AsyncGenerator, Callable, Generator, Sequence
from typing import Any, Self

from httpx import URL, Request
from langchain_core.callbacks import AsyncCallbackManagerForLLMRun, CallbackManagerForLLMRun
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGenerationChunk, ChatResult
from pydantic import Field, model_validator

from uipath_langchain_client.base_client import UiPathBaseChatModel
from uipath_langchain_client.settings import (
    ApiFlavor,
    ApiType,
    RoutingMode,
    UiPathAPIConfig,
    VendorType,
)

try:
    from google.genai.client import Client
    from google.genai.types import Content, HttpOptions, Tool
    from langchain_google_genai import ChatGoogleGenerativeAI
except ImportError as e:
    raise ImportError(
        "The 'google' extra is required to use UiPathChatGoogleGenerativeAI. "
        "Install it with: uv add uipath-langchain-client[google]"
    ) from e


class UiPathChatGoogleGenerativeAI(UiPathBaseChatModel, ChatGoogleGenerativeAI):
    api_config: UiPathAPIConfig = UiPathAPIConfig(
        api_type=ApiType.COMPLETIONS,
        routing_mode=RoutingMode.PASSTHROUGH,
        vendor_type=VendorType.VERTEXAI,
        api_flavor=ApiFlavor.GENERATE_CONTENT,
        api_version="v1beta1",
        freeze_base_url=True,
    )

    # Override fields to avoid errors when instantiating the class
    model: str = Field(default="", alias="model_name")
    project: str | None = "PLACEHOLDER"
    location: str | None = "PLACEHOLDER"

    def _format_tools(
        self,
        tools: Sequence[Any] | None = None,
        *args: Any,
        **kwargs: Any,
    ) -> list[Tool] | None:
        if not isinstance(tools, Sequence):
            return super()._format_tools(tools, *args, **kwargs)

        # Native Google tools and mixed built-ins may already have been converted
        # at bind time, leaving no original function schemas to restore.
        schemas: dict[str, dict[str, Any]] = {}
        request_tools = None
        for index, tool in enumerate(tools):
            match tool:
                case {"type": "function", "function": {"name": name} as function}:
                    # LangChain writes parameters in place and its legacy Schema
                    # conversion can reject valid JSON Schema before we restore it.
                    if request_tools is None:
                        request_tools = list(tools)
                    function = dict(function)
                    if isinstance(function.get("parameters"), dict):
                        schemas[name] = function.pop("parameters")
                    request_tools[index] = {**tool, "function": function}

        formatted = super()._format_tools(request_tools or tools, *args, **kwargs)
        if not schemas:
            return formatted

        for tool in formatted or ():
            for declaration in tool.function_declarations or ():
                if declaration.name is not None and declaration.name in schemas:
                    declaration.parameters = None
                    declaration.parameters_json_schema = schemas[declaration.name]
        return formatted

    def _prepare_request(
        self,
        messages: list[BaseMessage],
        *,
        _original_names: dict[str, str] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        # Let LangChain match schemas, tool choices and signed history by original name first.
        request = super()._prepare_request(messages, **kwargs)
        config = request["config"]
        seen: dict[str, str] = {}

        def gemini_name(name: str) -> str:
            alias = ("_" + name)[:64] if name and name[0] in "-0123456789" else name
            previous = seen.setdefault(alias, name)
            if previous != name:
                raise ValueError(f"Tools {previous!r} and {name!r} share Gemini name {alias!r}")
            return alias

        # Native Tool and ToolConfig objects can be shared with the caller.
        for index, tool in enumerate(config.tools or ()):
            config.tools[index] = self._rename_declarations(tool, gemini_name, _original_names)

        calling = config.tool_config and config.tool_config.function_calling_config
        if calling and calling.allowed_function_names:
            allowed = [gemini_name(name) for name in calling.allowed_function_names]
            if allowed != calling.allowed_function_names:
                config.tool_config = config.tool_config.model_copy(deep=True)
                config.tool_config.function_calling_config.allowed_function_names = allowed

        self._rename_history(request["contents"], gemini_name)
        return request

    @staticmethod
    def _rename_declarations(
        tool: Tool,
        gemini_name: Callable[[str], str],
        original_names: dict[str, str] | None,
    ) -> Tool:
        if not tool.function_declarations:
            return tool

        renamed = None
        for index, declaration in enumerate(tool.function_declarations):
            name = declaration.name
            if not name or (alias := gemini_name(name)) == name:
                continue
            if renamed is None:
                renamed = tool.function_declarations.copy()
            renamed[index] = declaration.model_copy(update={"name": alias})
            if original_names is not None:
                original_names[alias] = name

        if renamed is None:
            return tool
        return tool.model_copy(update={"function_declarations": renamed})

    @staticmethod
    def _rename_history(contents: Sequence[Content], gemini_name: Callable[[str], str]) -> None:
        # History may include tools that are no longer bound.
        for content in contents:
            for part in content.parts or ():
                for function in (part.function_call, part.function_response):
                    if function and function.name:
                        function.name = gemini_name(function.name)

    @staticmethod
    def _restore_tool_names(message: BaseMessage, names: dict[str, str]) -> None:
        if not names or not isinstance(message, AIMessage):
            return
        chunks = message.tool_call_chunks if isinstance(message, AIMessageChunk) else ()
        calls = [*message.tool_calls, *message.invalid_tool_calls, *chunks]
        if function_call := message.additional_kwargs.get("function_call"):
            calls.append(function_call)
        for call in calls:
            name = call.get("name")
            if name in names:
                call["name"] = names[name]

    # All four upstream paths build a request and parse the reply independently.
    # Pass a per-call map through to _prepare_request, never store aliases on the model.
    def _uipath_generate(self, *args: Any, **kwargs: Any) -> ChatResult:
        names: dict[str, str] = {}
        result = super()._uipath_generate(*args, _original_names=names, **kwargs)
        for generation in result.generations:
            self._restore_tool_names(generation.message, names)
        return result

    async def _uipath_agenerate(self, *args: Any, **kwargs: Any) -> ChatResult:
        names: dict[str, str] = {}
        result = await super()._uipath_agenerate(*args, _original_names=names, **kwargs)
        for generation in result.generations:
            self._restore_tool_names(generation.message, names)
        return result

    def _uipath_stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> Generator[ChatGenerationChunk, None, None]:
        names: dict[str, str] = {}
        # Notify event callbacks only after restoring the original names.
        for chunk in super()._uipath_stream(messages, stop=stop, _original_names=names, **kwargs):
            self._restore_tool_names(chunk.message, names)
            if run_manager:
                run_manager.on_llm_new_token(chunk.text, chunk=chunk)
            yield chunk

    async def _uipath_astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> AsyncGenerator[ChatGenerationChunk, None]:
        names: dict[str, str] = {}
        async for chunk in super()._uipath_astream(
            messages, stop=stop, _original_names=names, **kwargs
        ):
            self._restore_tool_names(chunk.message, names)
            if run_manager:
                await run_manager.on_llm_new_token(chunk.text, chunk=chunk)
            yield chunk

    @model_validator(mode="after")
    def setup_uipath_client(self) -> Self:
        def fix_url_for_streaming(request: Request):
            if request.headers.get("X-UiPath-Streaming-Enabled") == "true":
                request.url = URL(request.url).copy_add_param("alt", "sse")

        async def fix_url_for_streaming_async(request: Request):
            if request.headers.get("X-UiPath-Streaming-Enabled") == "true":
                request.url = URL(request.url).copy_add_param("alt", "sse")

        self.uipath_sync_client.event_hooks["request"].append(fix_url_for_streaming)
        self.uipath_async_client.event_hooks["request"].append(fix_url_for_streaming_async)

        self.client = Client(
            vertexai=True,
            api_key="PLACEHOLDER",
            http_options=HttpOptions(
                base_url=str(self.uipath_sync_client.base_url),
                headers=dict(self.uipath_sync_client.headers),
                retry_options=None,  # handled by the UiPath client
                httpx_client=self.uipath_sync_client,
                httpx_async_client=self.uipath_async_client,
            ),
        )
        return self
