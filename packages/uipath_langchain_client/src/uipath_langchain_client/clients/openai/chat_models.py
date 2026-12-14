import inspect
from collections.abc import Awaitable, Callable, Container
from typing import Self

from httpx import Request
from pydantic import Field, SecretStr, model_validator

from uipath_langchain_client.base_client import UiPathBaseChatModel
from uipath_langchain_client.clients.openai.tool_call_extras import (
    OpenAIToolCallExtrasMixin,
)
from uipath_langchain_client.clients.openai.utils import fix_url_and_api_flavor_header
from uipath_langchain_client.settings import (
    ApiFlavor,
    ApiType,
    RoutingMode,
    UiPathAPIConfig,
    VendorType,
)

try:
    from langchain_openai.chat_models import AzureChatOpenAI, ChatOpenAI
    from openai import AsyncAzureOpenAI, AsyncOpenAI, AzureOpenAI, OpenAI
    from openai.resources.chat.completions import Completions
    from openai.resources.responses import Responses
except ImportError as e:
    raise ImportError(
        "The 'openai' extra is required to use UiPathChatOpenAI and UiPathAzureChatOpenAI. "
        "Install it with: uv add uipath-langchain-client[openai]"
    ) from e


def _sdk_request_keys(*methods: Callable[..., object]) -> frozenset[str] | None:
    """The keyword arguments the given SDK methods accept, or ``None`` if any of
    them takes ``**kwargs`` (then every key is accepted)."""
    keys: set[str] = set()
    for method in methods:
        for name, param in inspect.signature(method).parameters.items():
            if param.kind is inspect.Parameter.VAR_KEYWORD:
                return None
            if name != "self":
                keys.add(name)
    return frozenset(keys)


# LangChain sends model_kwargs as keyword arguments of chat.completions.create() or
# responses.create() (it picks the API per call, and renames the Chat Completions
# keys it moves to the Responses API), and the openai SDK raises TypeError on any
# other key. A key either method accepts is forwarded.
_OPENAI_REQUEST_KEYS = _sdk_request_keys(Completions.create, Responses.create)


class UiPathChatOpenAI(UiPathBaseChatModel, OpenAIToolCallExtrasMixin, ChatOpenAI):  # type: ignore[override]
    api_config: UiPathAPIConfig = UiPathAPIConfig(
        api_type=ApiType.COMPLETIONS,
        routing_mode=RoutingMode.PASSTHROUGH,
        vendor_type=VendorType.OPENAI,
        api_version="2025-04-01-preview",
        freeze_base_url=False,
    )
    api_flavor: ApiFlavor | str | None = None

    # Override fields to avoid errors when instantiating the class
    openai_api_key: SecretStr | None | Callable[[], str] | Callable[[], Awaitable[str]] = Field(
        alias="api_key", default=SecretStr("PLACEHOLDER")
    )

    def _model_kwargs_request_keys(self) -> Container[str] | None:
        return _OPENAI_REQUEST_KEYS

    @model_validator(mode="after")
    def setup_uipath_client(self) -> Self:
        if self.api_flavor is not None:
            self.api_config.api_flavor = self.api_flavor
            # Lock LangChain's use_responses_api to match the discovered flavor.
            # Without this, features like reasoning={} or certain model names
            # silently switch LangChain to the Responses API, which would fail
            # if the model only supports chat-completions (or vice versa).
            if self.api_flavor == ApiFlavor.CHAT_COMPLETIONS:
                self.use_responses_api = False
            elif self.api_flavor == ApiFlavor.RESPONSES:
                self.use_responses_api = True
        base_url = str(self.uipath_sync_client.base_url).rstrip("/")
        locked_flavor = str(self.api_config.api_flavor) if self.api_config.api_flavor else None

        def on_request(request: Request) -> None:
            fix_url_and_api_flavor_header(base_url, request, api_flavor=locked_flavor)

        async def on_request_async(request: Request) -> None:
            fix_url_and_api_flavor_header(base_url, request, api_flavor=locked_flavor)

        self.uipath_sync_client.event_hooks["request"].append(on_request)
        self.uipath_async_client.event_hooks["request"].append(on_request_async)

        self.root_client = OpenAI(
            api_key="PLACEHOLDER",
            max_retries=0,  # handled by the UiPath client
            http_client=self.uipath_sync_client,
            base_url=base_url,
        )
        self.root_async_client = AsyncOpenAI(
            api_key="PLACEHOLDER",
            max_retries=0,  # handled by the UiPath client
            http_client=self.uipath_async_client,
            base_url=base_url,
        )
        self.client = self.root_client.chat.completions
        self.async_client = self.root_async_client.chat.completions
        return self


class UiPathAzureChatOpenAI(UiPathBaseChatModel, AzureChatOpenAI):  # type: ignore[override]
    api_config: UiPathAPIConfig = UiPathAPIConfig(
        api_type=ApiType.COMPLETIONS,
        routing_mode=RoutingMode.PASSTHROUGH,
        vendor_type=VendorType.OPENAI,
        api_version="2025-04-01-preview",
        freeze_base_url=False,
    )
    api_flavor: ApiFlavor | str | None = None

    # Override fields to avoid errors when instantiating the class
    azure_endpoint: str | None = Field(default="PLACEHOLDER")
    openai_api_version: str | None = Field(default="PLACEHOLDER", alias="api_version")
    openai_api_key: SecretStr | None = Field(default=SecretStr("PLACEHOLDER"), alias="api_key")

    def _model_kwargs_request_keys(self) -> Container[str] | None:
        return _OPENAI_REQUEST_KEYS

    @model_validator(mode="after")
    def setup_uipath_client(self) -> Self:
        if self.api_flavor is not None:
            self.api_config.api_flavor = self.api_flavor
            if self.api_flavor == ApiFlavor.CHAT_COMPLETIONS:
                self.use_responses_api = False
            elif self.api_flavor == ApiFlavor.RESPONSES:
                self.use_responses_api = True
        base_url = str(self.uipath_sync_client.base_url).rstrip("/")
        locked_flavor = str(self.api_config.api_flavor) if self.api_config.api_flavor else None

        def on_request(request: Request) -> None:
            fix_url_and_api_flavor_header(base_url, request, api_flavor=locked_flavor)

        async def on_request_async(request: Request) -> None:
            fix_url_and_api_flavor_header(base_url, request, api_flavor=locked_flavor)

        self.uipath_sync_client.event_hooks["request"].append(on_request)
        self.uipath_async_client.event_hooks["request"].append(on_request_async)

        self.root_client = AzureOpenAI(
            azure_endpoint="PLACEHOLDER",
            api_version="PLACEHOLDER",
            api_key="PLACEHOLDER",
            max_retries=0,  # handled by the UiPath client
            http_client=self.uipath_sync_client,
        )
        self.root_async_client = AsyncAzureOpenAI(
            azure_endpoint="PLACEHOLDER",
            api_version="PLACEHOLDER",
            api_key="PLACEHOLDER",
            max_retries=0,  # handled by the UiPath client
            http_client=self.uipath_async_client,
        )
        self.client = self.root_client.chat.completions
        self.async_client = self.root_async_client.chat.completions
        return self
