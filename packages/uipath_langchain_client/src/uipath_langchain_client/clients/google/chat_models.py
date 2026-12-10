from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, Self, cast

from httpx import URL, Request
from langchain_core.language_models import LanguageModelInput
from langchain_core.messages import AIMessage
from langchain_core.runnables import Runnable, RunnableBinding
from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_to_openai_function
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
        _ToolChoiceType,
        convert_to_genai_function_declarations,
    )
    from langchain_google_genai.chat_models import ChatGoogleGenerativeAI
except ImportError as e:
    raise ImportError(
        "The 'google' extra is required to use UiPathChatGoogleGenerativeAI. "
        "Install it with: uv add uipath-langchain-client[google]"
    ) from e


if TYPE_CHECKING:
    from langchain_google_genai._function_utils import _ToolDict


class _BoundGeminiTools(list[dict[str, Any]]):
    def __init__(self, trace_schemas: list[dict[str, Any]], request_tools: list[Tool]) -> None:
        super().__init__(trace_schemas)
        self.request_tools = request_tools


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
        tools_to_format: list[dict[str, Any] | type | Callable[..., Any] | BaseTool] = []
        native_tools: list[Tool] = []
        integration_declarations: dict[str, FunctionDeclaration] = {}
        for tool in tools:
            if (
                isinstance(tool, BaseTool)
                and (tool.metadata or {}).get("tool_type") == "integration"
            ):
                function = convert_to_openai_function(tool)
                name = function["name"]
                description = function.get("description")
                integration_declarations[name] = FunctionDeclaration(
                    name=name,
                    description=description,
                    parameters_json_schema=function.get("parameters"),
                )
                # The placeholder holds this function's position through upstream grouping.
                tools_to_format.append({"name": name, "description": description})
            elif isinstance(tool, Tool):
                native_tools.append(tool)
            else:
                tools_to_format.append(tool)

        if not integration_declarations:
            return super().bind_tools(
                tools, tool_config=tool_config, tool_choice=tool_choice, **kwargs
            )

        binding = cast(
            RunnableBinding[LanguageModelInput, AIMessage],
            super().bind_tools(
                tools_to_format, tool_config=tool_config, tool_choice=tool_choice, **kwargs
            ),
        )
        bound_tools = binding.kwargs["tools"]
        # Reuse the native formatter when the fallback has dumped its Google Tools.
        used_fallback = bound_tools and "function_declarations" in bound_tools[0]
        formatted_tools = convert_to_genai_function_declarations(
            tools_to_format if used_fallback else bound_tools
        )
        for formatted_tool in formatted_tools:
            if formatted_tool.function_declarations:
                formatted_tool.function_declarations = [
                    integration_declarations.get(declaration.name or "", declaration)
                    for declaration in formatted_tool.function_declarations
                ]
        request_tools = [*native_tools, *formatted_tools]
        if used_fallback:
            trace_schemas = [
                tool.model_dump(mode="json", exclude_none=True) for tool in request_tools
            ]
        else:
            trace_schemas = [
                tool.model_dump(mode="json", exclude_none=True) for tool in native_tools
            ]
            for tool in bound_tools:
                declaration = integration_declarations.get(tool.get("function", {}).get("name"))
                if declaration is not None:
                    tool = {
                        **tool,
                        "function": {
                            **tool["function"],
                            "parameters": declaration.parameters_json_schema,
                        },
                    }
                trace_schemas.append(tool)
        return binding.bind(tools=_BoundGeminiTools(trace_schemas, request_tools))

    def _format_tools(
        self,
        tools: Sequence[_ToolDict | Tool] | None = None,
        functions: Sequence[FunctionDeclaration | dict[str, Any] | Callable[..., Any]]
        | None = None,
    ) -> list | None:
        if isinstance(tools, _BoundGeminiTools):
            tools = tools.request_tools
        return super()._format_tools(tools, functions)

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
