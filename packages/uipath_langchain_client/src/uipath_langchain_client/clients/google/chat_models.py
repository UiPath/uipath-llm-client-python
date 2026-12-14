from collections.abc import Callable, Sequence
from typing import Any, Self

from httpx import URL, Request
from langchain_core.language_models import LanguageModelInput
from langchain_core.messages import AIMessage
from langchain_core.runnables import Runnable, RunnableBinding
from langchain_core.tools import BaseTool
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
    from langchain_google_genai._function_utils import _ToolChoiceType, _ToolDict
    from langchain_google_genai.chat_models import ChatGoogleGenerativeAI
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

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Callable[..., Any] | BaseTool | Tool],
        tool_config: dict | ToolConfig | None = None,
        *,
        tool_choice: _ToolChoiceType | bool | None = None,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, AIMessage]:
        binding = super().bind_tools(
            tools, tool_config=tool_config, tool_choice=tool_choice, **kwargs
        )
        integration_names = {
            tool.name
            for tool in tools
            if isinstance(tool, BaseTool)
            and (tool.metadata or {}).get("tool_type") == "integration"
        }
        # With Google built-ins or native tools, LangChain may already have converted
        # the whole list to Google declarations. The original schemas are then lost.
        if integration_names and isinstance(binding, RunnableBinding):
            for tool in binding.kwargs["tools"]:
                if tool.get("function", {}).get("name") in integration_names:
                    tool["tool_type"] = "integration"
        return binding

    def _format_tools(
        self,
        tools: Sequence[_ToolDict | Tool] | None = None,
        functions: Sequence[FunctionDeclaration | dict[str, Any] | Callable[..., Any]]
        | None = None,
    ) -> list | None:
        schemas = {}
        request_tools = list(tools or ())
        for index, tool in enumerate(request_tools):
            match tool:
                case {"tool_type": "integration", "function": dict() as function}:
                    schemas[function["name"]] = function["parameters"]
                    # LangChain overwrites parameters in place for schemas without properties.
                    request_tools[index] = {**tool, "function": function.copy()}

        formatted = super()._format_tools(request_tools, functions)
        for tool in formatted or ():
            for declaration in tool.function_declarations or ():
                if declaration.name in schemas:
                    declaration.parameters = None
                    declaration.parameters_json_schema = schemas[declaration.name]
        return formatted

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
