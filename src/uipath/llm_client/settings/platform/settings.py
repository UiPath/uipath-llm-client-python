"""Base settings for UiPath Platform (AgentHub/Orchestrator) client."""

import os
from collections.abc import Mapping
from contextvars import ContextVar
from typing import Any, Self
from urllib.parse import quote

from pydantic import Field, PrivateAttr, SecretStr, model_validator
from typing_extensions import override
from uipath.platform import UiPath
from uipath.platform.common import (
    EndpointManager,
    resolve_coded_agenthub_config,
    resolve_service_url,
)
from uipath.platform.common._config import UiPathConfig
from uipath.platform.common.constants import (
    ENV_BASE_URL,
    ENV_FOLDER_KEY,
    ENV_JOB_KEY,
    ENV_ORGANIZATION_ID,
    ENV_PROCESS_KEY,
    ENV_TENANT_ID,
    ENV_UIPATH_ACCESS_TOKEN,
    ENV_UIPATH_TRACE_ID,
    HEADER_AGENTHUB_CONFIG,
    HEADER_FOLDER_KEY,
    HEADER_INTERNAL_ACCOUNT_ID,
    HEADER_INTERNAL_TENANT_ID,
    HEADER_JOB_KEY,
    HEADER_LICENSING_CONTEXT,
    HEADER_PROCESS_KEY,
    HEADER_TRACE_ID,
)

from uipath.llm_client.settings.base import UiPathAPIConfig, UiPathBaseSettings
from uipath.llm_client.settings.constants import (
    HEADER_LLMGATEWAY_STICKY_SESSION,
    HEADER_LLMGATEWAY_STICKY_SESSION_TRANSACTION_ID,
    ApiType,
    RoutingMode,
)
from uipath.llm_client.settings.platform.job_token import can_report_job_token
from uipath.llm_client.settings.platform.utils import (
    is_token_expired,
    try_parse_access_token,
)

# The job whose environment token __init__ is validating; validators run before __init__ can record it.
_validating_job_key: ContextVar[str | None] = ContextVar("_validating_job_key", default=None)


class PlatformBaseSettings(UiPathBaseSettings):
    """Configuration settings for UiPath Platform (AgentHub/Orchestrator) client requests.

    These settings handle routing, authentication, and tracking for requests to UiPath's
    LLM services. The EndpointManager transparently selects between AgentHub and Orchestrator
    endpoints based on service availability and the UIPATH_LLM_SERVICE environment variable.

    Attributes:
        access_token: Access token for authentication.
        base_url: Base URL of the UiPath Platform API.
        tenant_id: Tenant ID for request routing.
        organization_id: Organization ID for request routing.
        client_id: Client ID for OAuth authentication.
        client_secret: Client secret for OAuth authentication.
        client_scope: OAuth scope for authentication.
        agenthub_config: AgentHub configuration for tracing.
        process_key: Process key for tracing.
        job_key: Job key for tracing.
    """

    # Authentication fields - retrieved from uipath auth as well
    access_token: SecretStr = Field(default=..., validation_alias=ENV_UIPATH_ACCESS_TOKEN)
    base_url: str = Field(default=..., validation_alias=ENV_BASE_URL)
    tenant_id: str = Field(default=..., validation_alias=ENV_TENANT_ID)
    organization_id: str = Field(default=..., validation_alias=ENV_ORGANIZATION_ID)

    # Credentials used for refreshing the access token
    client_id: str | None = Field(default=None)
    refresh_token: SecretStr | None = Field(default=None, validation_alias="UIPATH_REFRESH_TOKEN")

    # AgentHub configuration (used for discovery)
    agenthub_config: str | None = Field(default=None, validation_alias="UIPATH_AGENTHUB_CONFIG")

    # Tracing configuration
    process_key: str | None = Field(default=None, validation_alias=ENV_PROCESS_KEY)
    folder_key: str | None = Field(default=None, validation_alias=ENV_FOLDER_KEY)
    job_key: str | None = Field(default=None, validation_alias=ENV_JOB_KEY)
    trace_id: str | None = Field(default=None, validation_alias=ENV_UIPATH_TRACE_ID)

    _job_token_source: tuple[str, SecretStr] | None = PrivateAttr(default=None)

    def __init__(self, **values: Any) -> None:
        job_key = os.getenv(ENV_JOB_KEY)
        environment_token = os.getenv(ENV_UIPATH_ACCESS_TOKEN)
        token_from_job_environment = (
            job_key
            and environment_token
            and "access_token" not in values
            and ENV_UIPATH_ACCESS_TOKEN not in values
        )
        validating = _validating_job_key.set(job_key if token_from_job_environment else None)
        try:
            super().__init__(**values)
        finally:
            _validating_job_key.reset(validating)
        if (
            job_key
            and token_from_job_environment
            and self.access_token.get_secret_value() == environment_token
        ):
            self._job_token_source = (job_key, self.access_token)

    @property
    def _environment_token_job_key(self) -> str | None:
        if self._job_token_source is not None and self.refresh_token is None:
            job_key, original_token = self._job_token_source
            if self.access_token == original_token:
                return job_key
        return None

    def _job_replaces_token(self, access_token: str) -> bool:
        # A later validation of this instance runs without __init__'s mark.
        job_key = _validating_job_key.get() or self._environment_token_job_key
        if (
            job_key is None
            or self.refresh_token is not None
            or access_token != os.getenv(ENV_UIPATH_ACCESS_TOKEN)
        ):
            return False
        return can_report_job_token(job_key)

    @model_validator(mode="after")
    def validate_environment(self) -> Self:
        """Validate access token expiry and extract client_id.

        A job's expired environment token passes when uipath-platform can report
        the job's current token, because the client sends that one on each request.
        """
        access_token = self.access_token.get_secret_value()
        if is_token_expired(access_token) and not self._job_replaces_token(access_token):
            raise ValueError(
                "Access token is expired. Try running `uipath auth` to refresh the token."
            )

        # The access token may be any form, not just a JWT (e.g. opaque
        # reference tokens). Only extract client_id when it is a parseable JWT.
        parsed_token_data = try_parse_access_token(access_token)
        if parsed_token_data is not None:
            self.client_id = parsed_token_data.get("client_id")
        return self

    @model_validator(mode="after")
    def default_agenthub_config_for_design_time(self) -> Self:
        """Default ``agenthub_config`` to the coded-agent playground marker at design time.

        When no explicit ``agenthub_config`` was supplied (env ``UIPATH_AGENTHUB_CONFIG``
        unset and no caller override), a design-time run — local, Studio Web, or a debug
        session — sends ``codedagentsplayground`` so its LLM calls draw the
        CodedAgents.Playground licensing pool. A deployed run keeps ``agenthub_config``
        None, which the gateway resolves to AgentHub.LLM.

        Callers that pass an explicit value — low-code agents and evaluators go through
        ``get_chat_model(agenthub_config=...)``, which overrides via ``model_copy`` (that
        does not re-run this validator) — are unaffected. An explicit empty string is left
        as an intentional opt-out.

        The design-time-vs-deployed decision is the shared ``resolve_coded_agenthub_config``
        helper from ``uipath.platform`` so all coded frameworks classify runs identically.
        """
        if self.agenthub_config is None:
            self.agenthub_config = resolve_coded_agenthub_config()
        return self

    @staticmethod
    def _format_endpoint(endpoint: str, **kwargs: str | None) -> str:
        """Format an endpoint template, stripping query params with None values."""
        # Remove query parameters whose values are None
        if "?" in endpoint:
            base, query = endpoint.split("?", 1)
            params = [
                p
                for p in query.split("&")
                if not any(f"{{{k}}}" in p for k, v in kwargs.items() if v is None)
            ]
            endpoint = f"{base}?{'&'.join(params)}" if params else base
        return endpoint.format(**{k: v for k, v in kwargs.items() if v is not None})

    @override
    def build_base_url(
        self,
        *,
        model_name: str | None = None,
        api_config: UiPathAPIConfig | None = None,
    ) -> str:
        """Build the base URL for API requests."""
        if model_name is None:
            raise ValueError("model_name is required for PlatformBaseSettings.build_base_url")
        if api_config is None:
            raise ValueError("api_config is required for PlatformBaseSettings.build_base_url")
        if (
            api_config.routing_mode == RoutingMode.NORMALIZED
            and api_config.api_type == ApiType.COMPLETIONS
        ):
            endpoint_path = EndpointManager.get_normalized_endpoint()
        elif (
            api_config.routing_mode == RoutingMode.NORMALIZED
            and api_config.api_type == ApiType.EMBEDDINGS
        ):
            raise ValueError(
                "Normalized embeddings are not supported on UiPath Platform (AgentHub/Orchestrator). "
                "Use passthrough routing mode for embeddings instead."
            )
        elif (
            api_config.routing_mode == RoutingMode.PASSTHROUGH
            and api_config.api_type == ApiType.COMPLETIONS
        ):
            endpoint = EndpointManager.get_vendor_endpoint()
            endpoint_path = self._format_endpoint(
                endpoint,
                model=self._model_path_segment(model_name),
                vendor=api_config.vendor_type,
                api_version=api_config.api_version,
            )
        elif (
            api_config.routing_mode == RoutingMode.PASSTHROUGH
            and api_config.api_type == ApiType.DECISIONS
        ):
            endpoint_path = self._format_endpoint(
                EndpointManager.get_vendor_decisions_endpoint(),
                model=self._model_path_segment(model_name),
                vendor=api_config.vendor_type,
            )
        elif (
            api_config.routing_mode == RoutingMode.PASSTHROUGH
            and api_config.api_type == ApiType.EMBEDDINGS
        ):
            if api_config.vendor_type is not None and api_config.vendor_type != "openai":
                raise ValueError(
                    f"Platform embeddings endpoint only supports OpenAI-compatible models, "
                    f"got vendor_type='{api_config.vendor_type}'."
                )
            endpoint = EndpointManager.get_embeddings_endpoint()
            endpoint_path = self._format_endpoint(
                endpoint,
                model=self._model_path_segment(model_name),
                api_version=api_config.api_version,
            )
        else:
            raise ValueError(f"Invalid API configuration: {api_config}")

        override_url = resolve_service_url(endpoint_path)
        if override_url:
            return override_url
        return f"{self.base_url}/{endpoint_path}"

    @override
    def build_auth_headers(
        self,
        *,
        model_name: str | None = None,
        api_config: UiPathAPIConfig | None = None,
    ) -> Mapping[str, str]:
        """Build authentication and routing headers for API requests.

        Mirrors the platform-wide header convention (see
        ``uipath.platform.common.constants``): routing headers come from the
        configured org/tenant, tracing headers come from pydantic fields
        (which pull from env vars), and licensing context is read dynamically
        from ``UiPathConfig`` at call time so updates are picked up without
        rebuilding settings.

        When the run has a conversation id or a job key, the LLM Gateway
        sticky-session headers are added with that id as the transaction id, so
        every request of the run is served by the same model deployment.
        """
        headers: dict[str, str] = {
            HEADER_INTERNAL_ACCOUNT_ID: self.organization_id,
            HEADER_INTERNAL_TENANT_ID: self.tenant_id,
        }
        if self.agenthub_config:
            headers[HEADER_AGENTHUB_CONFIG] = self.agenthub_config
        if self.process_key:
            headers[HEADER_PROCESS_KEY] = quote(self.process_key, safe="")
        if self.folder_key:
            headers[HEADER_FOLDER_KEY] = self.folder_key
        if self.job_key:
            headers[HEADER_JOB_KEY] = self.job_key
        if self.trace_id:
            headers[HEADER_TRACE_ID] = self.trace_id
        if licensing_context := UiPathConfig.licensing_context:
            headers[HEADER_LICENSING_CONTEXT] = licensing_context
        if transaction_id := UiPathConfig.conversation_id or self.job_key:
            headers[HEADER_LLMGATEWAY_STICKY_SESSION] = "true"
            headers[HEADER_LLMGATEWAY_STICKY_SESSION_TRANSACTION_ID] = transaction_id
        return headers

    @override
    def _discovery_cache_key(self) -> tuple[str, ...]:
        return (self.base_url, self.organization_id, self.tenant_id)

    @override
    def _fetch_available_models(self) -> list[dict[str, Any]]:
        models = UiPath().agenthub.get_available_llm_models(
            headers=dict(self.build_auth_headers()),
            include_deprecated_models=True,
        )
        return [model.model_dump(by_alias=True) for model in models]
