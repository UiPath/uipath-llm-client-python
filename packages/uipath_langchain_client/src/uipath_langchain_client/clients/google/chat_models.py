from collections.abc import Sequence
from typing import Any, Self

from httpx import URL, Request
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
    from google.genai.types import HttpOptions, Tool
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
