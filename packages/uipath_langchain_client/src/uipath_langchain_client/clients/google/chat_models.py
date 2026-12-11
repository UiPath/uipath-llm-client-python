from collections.abc import Callable, Sequence
from typing import Any, Self

from httpx import URL, Request
from langchain_core.language_models import LanguageModelInput
from langchain_core.messages import AIMessage
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_to_openai_tool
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
    from google.genai.types import FunctionDeclaration, HttpOptions, Tool, ToolConfig
    from langchain_google_genai._function_utils import (
        _FunctionDeclarationLike,
        _ToolChoiceType,
        _ToolDict,
    )
    from langchain_google_genai.chat_models import ChatGoogleGenerativeAI, _FunctionDeclarationType
except ImportError as e:
    raise ImportError(
        "The 'google' extra is required to use UiPathChatGoogleGenerativeAI. "
        "Install it with: uv add uipath-langchain-client[google]"
    ) from e


def _json_schema_declaration(tool: _FunctionDeclarationLike) -> FunctionDeclaration:
    if isinstance(tool, FunctionDeclaration):
        return tool
    if isinstance(tool, dict) and "parameters_json_schema" in tool:
        return FunctionDeclaration.model_validate(tool)

    function = convert_to_openai_tool(tool)["function"]
    # The upstream typed Schema conversion filters out additionalProperties and const.
    return FunctionDeclaration(
        name=function["name"],
        description=function.get("description") or None,
        parameters_json_schema=function.get("parameters"),
    )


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

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Callable[..., Any] | BaseTool | Tool],
        tool_config: dict | ToolConfig | None = None,
        *,
        tool_choice: _ToolChoiceType | bool | None = None,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, AIMessage]:
        """Bind tools while retaining LangChain's function descriptors."""
        bound_tools: list[dict[str, Any] | Tool] = []
        for tool in tools:
            if isinstance(tool, Tool):
                bound_tools.append(tool)
                continue

            try:
                bound_tools.append(convert_to_openai_tool(tool))
            except ValueError:
                if not isinstance(tool, dict):
                    raise
                # Keep Gemini dictionaries intact until the request is formatted.
                bound_tools.append(tool)

        if tool_choice:
            kwargs["tool_choice"] = tool_choice
        if tool_config:
            kwargs["tool_config"] = tool_config
        return self.bind(tools=bound_tools, **kwargs)

    def _format_tools(
        self,
        tools: Sequence[_ToolDict | Tool] | None = None,
        functions: Sequence[_FunctionDeclarationType] | None = None,
    ) -> list[Tool] | None:
        if not tools:
            return super()._format_tools(tools, functions)

        request_tools: list[_ToolDict | Tool] = []
        declarations: list[FunctionDeclaration] = []
        for tool in tools:
            if isinstance(tool, Tool):
                request_tools.append(tool)
            elif tool.get("type") == "function" and isinstance(
                function := tool.get("function"), dict
            ):
                declarations.append(_json_schema_declaration(function))
            elif (group := tool.get("function_declarations")) is not None:
                if not isinstance(group, Sequence):
                    raise ValueError(
                        f"function_declarations should be a sequence, got {type(group)}"
                    )
                declarations.extend(_json_schema_declaration(declaration) for declaration in group)
                # Delegate any built-in fields on the same descriptor to LangChain.
                request_tools.append({**tool, "function_declarations": []})
            else:
                request_tools.append(tool)

        if declarations:
            request_tools.append(Tool(function_declarations=declarations))
        return super()._format_tools(request_tools, functions)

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
