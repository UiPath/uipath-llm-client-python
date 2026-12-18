"""Tests for PlatformSettings."""

import base64
import json
import os
import time
from contextlib import contextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from httpx import AsyncClient, Client, MockTransport, Request, Response
from pydantic import BaseModel, SecretStr, ValidationError
from uipath.platform import common as platform_common

from uipath.llm_client.httpx_client import UiPathHttpxAsyncClient
from uipath.llm_client.settings import PlatformSettings, UiPathAPIConfig
from uipath.llm_client.settings.base import UiPathBaseSettings
from uipath.llm_client.settings.constants import ApiType, RoutingMode


class TestPlatformSettings:
    """Tests for PlatformSettings."""

    def test_build_base_url_passthrough(
        self, platform_env_vars, mock_platform_auth, passthrough_api_config
    ):
        """Test build_base_url for passthrough completions mode."""
        with patch.dict(os.environ, platform_env_vars, clear=True):
            settings = PlatformSettings()
            url = settings.build_base_url(
                model_name="gpt-4o",
                api_config=passthrough_api_config,
            )
            assert "llm/raw/vendor/openai/model/gpt-4o/completions" in url

    def test_build_base_url_passthrough_decisions(self, platform_env_vars, mock_platform_auth):
        """Test build_base_url for the passthrough decisions route."""
        api_config = UiPathAPIConfig(
            api_type=ApiType.DECISIONS,
            routing_mode=RoutingMode.PASSTHROUGH,
            vendor_type="typesafe",
        )
        with patch.dict(os.environ, platform_env_vars, clear=True):
            settings = PlatformSettings()
            url = settings.build_base_url(model_name="jev-1.13.0", api_config=api_config)
            assert url.endswith("llm/raw/vendor/typesafe/model/jev-1.13.0/decisions")

    @pytest.mark.parametrize(
        ("api_type", "route"),
        [(ApiType.COMPLETIONS, "completions"), (ApiType.DECISIONS, "decisions")],
    )
    def test_build_base_url_encodes_slash_in_model_name(
        self, platform_env_vars, mock_platform_auth, api_type, route
    ):
        """A model name containing '/' is sent as one encoded path segment."""
        api_config = UiPathAPIConfig(
            api_type=api_type,
            routing_mode=RoutingMode.PASSTHROUGH,
            vendor_type="openai",
        )
        with patch.dict(os.environ, platform_env_vars, clear=True):
            settings = PlatformSettings(encode_model_name=True)
            url = settings.build_base_url(model_name="qwen/qwen3.8-27b", api_config=api_config)
            assert url.endswith(f"llm/raw/vendor/openai/model/qwen%2Fqwen3.8-27b/{route}")

    def test_build_base_url_passthrough_with_api_version(
        self, platform_env_vars, mock_platform_auth
    ):
        """Test build_base_url for passthrough completions with api_version (vendor endpoint ignores it)."""
        api_config = UiPathAPIConfig(
            api_type=ApiType.COMPLETIONS,
            routing_mode=RoutingMode.PASSTHROUGH,
            vendor_type="openai",
            api_version="2025-03-01",
        )
        with patch.dict(os.environ, platform_env_vars, clear=True):
            settings = PlatformSettings()
            url = settings.build_base_url(
                model_name="gpt-4o",
                api_config=api_config,
            )
            assert "llm/raw/vendor/openai/model/gpt-4o/completions" in url
            assert "api-version" not in url

    def test_build_base_url_normalized(
        self, platform_env_vars, mock_platform_auth, normalized_api_config
    ):
        """Test build_base_url for normalized mode."""
        with patch.dict(os.environ, platform_env_vars, clear=True):
            settings = PlatformSettings()
            url = settings.build_base_url(
                model_name="gpt-4o",
                api_config=normalized_api_config,
            )
            assert "agenthub_/llm/api/chat/completions" in url

    def test_build_base_url_uses_service_override_when_set(
        self, platform_env_vars, mock_platform_auth, normalized_api_config
    ):
        """A UIPATH_SERVICE_URL_<SERVICE> override redirects to the local server,
        stripping the org/tenant and service prefix."""
        env = {
            **platform_env_vars,
            "UIPATH_SERVICE_URL_AGENTHUB": "http://localhost:8080",
        }
        with patch.dict(os.environ, env, clear=True):
            settings = PlatformSettings()
            url = settings.build_base_url(
                model_name="gpt-4o",
                api_config=normalized_api_config,
            )
            assert url == "http://localhost:8080/llm/api/chat/completions"

    def test_build_base_url_ignores_unrelated_service_override(
        self, platform_env_vars, mock_platform_auth, normalized_api_config
    ):
        """An override for a different service must not affect the built URL."""
        env = {
            **platform_env_vars,
            "UIPATH_SERVICE_URL_ORCHESTRATOR": "http://localhost:8080",
        }
        with patch.dict(os.environ, env, clear=True):
            settings = PlatformSettings()
            url = settings.build_base_url(
                model_name="gpt-4o",
                api_config=normalized_api_config,
            )
            assert "localhost" not in url
            assert "agenthub_/llm/api/chat/completions" in url

    def test_build_auth_headers_omits_agenthub_config_when_deployed(
        self, platform_env_vars, mock_platform_auth
    ):
        """A deployed run (real job, not a Studio Web project, not a debug session)
        keeps ``agenthub_config`` None, so the header is omitted -> AgentHub.LLM."""
        env = {**platform_env_vars, "UIPATH_JOB_KEY": "deployed-job"}
        with patch.dict(os.environ, env, clear=True):
            settings = PlatformSettings()
            assert settings.agenthub_config is None
            headers = settings.build_auth_headers()
            assert "x-uipath-agenthub-config" not in headers
            assert headers["x-uipath-jobkey"] == "deployed-job"

    def test_agenthub_config_defaults_to_coded_playground_at_design_time(
        self, platform_env_vars, mock_platform_auth
    ):
        """A design-time run (no job key) defaults ``agenthub_config`` to the coded
        playground marker so LLM calls draw the CodedAgents.Playground pool."""
        with patch.dict(os.environ, platform_env_vars, clear=True):
            settings = PlatformSettings()
            assert settings.agenthub_config == "codedagentsplayground"
            headers = settings.build_auth_headers()
            assert headers["x-uipath-agenthub-config"] == "codedagentsplayground"

    def test_studio_web_run_is_design_time(self, platform_env_vars, mock_platform_auth):
        """A Studio Web run (job key present but a studio project) is design-time,
        not deployed -> coded playground marker."""
        env = {
            **platform_env_vars,
            "UIPATH_JOB_KEY": "sw-debug-job",
            "UIPATH_PROJECT_ID": "some-project-id",
        }
        with patch.dict(os.environ, env, clear=True):
            settings = PlatformSettings()
            assert settings.agenthub_config == "codedagentsplayground"

    def test_explicit_agenthub_config_env_overrides_design_time_default(
        self, platform_env_vars, mock_platform_auth
    ):
        """An explicit ``UIPATH_AGENTHUB_CONFIG`` wins over the design-time default."""
        env = {**platform_env_vars, "UIPATH_AGENTHUB_CONFIG": "agentsplayground"}
        with patch.dict(os.environ, env, clear=True):
            settings = PlatformSettings()
            assert settings.agenthub_config == "agentsplayground"

    def test_build_auth_headers_with_tracing(self, platform_env_vars, mock_platform_auth):
        """Test build_auth_headers includes tracing headers when set."""
        env = {
            **platform_env_vars,
            "UIPATH_AGENTHUB_CONFIG": "test-config",
            "UIPATH_PROCESS_KEY": "test-process",
            "UIPATH_JOB_KEY": "test-job",
        }
        with patch.dict(os.environ, env, clear=True):
            settings = PlatformSettings()
            headers = settings.build_auth_headers()
            assert headers["x-uipath-agenthub-config"] == "test-config"
            assert headers["x-uipath-processkey"] == "test-process"
            assert headers["x-uipath-jobkey"] == "test-job"

    def test_build_auth_headers_process_key_is_url_encoded(
        self, platform_env_vars, mock_platform_auth
    ):
        """Process key must be URL-encoded for safe transport in headers."""
        env = {
            **platform_env_vars,
            "UIPATH_PROCESS_KEY": "path/with+special=chars",
        }
        with patch.dict(os.environ, env, clear=True):
            settings = PlatformSettings()
            headers = settings.build_auth_headers()
            assert headers["x-uipath-processkey"] == "path%2Fwith%2Bspecial%3Dchars"

    def test_build_auth_pipeline_returns_auth(self, platform_env_vars, mock_platform_auth):
        """Test build_auth_pipeline returns an Auth instance."""
        from httpx import Auth

        with patch.dict(os.environ, platform_env_vars, clear=True):
            settings = PlatformSettings()
            auth = settings.build_auth_pipeline()
            assert isinstance(auth, Auth)

    def test_build_auth_pipeline_with_access_token(self, platform_env_vars, mock_platform_auth):
        """Test auth pipeline uses access_token when provided."""
        from uipath.llm_client.settings.platform.auth import PlatformAuth

        with patch.dict(os.environ, platform_env_vars, clear=True):
            settings = PlatformSettings()
            auth = settings.build_auth_pipeline()
            assert isinstance(auth, PlatformAuth)

    def test_build_base_url_passthrough_embeddings(self, platform_env_vars, mock_platform_auth):
        """Test build_base_url for passthrough embeddings with api_version."""
        api_config = UiPathAPIConfig(
            api_type=ApiType.EMBEDDINGS,
            routing_mode=RoutingMode.PASSTHROUGH,
            vendor_type="openai",
            api_version="2024-02-01",
        )
        with patch.dict(os.environ, platform_env_vars, clear=True):
            settings = PlatformSettings()
            url = settings.build_base_url(
                model_name="text-embedding-3-large",
                api_config=api_config,
            )
            assert "embeddings" in url
            assert "text-embedding-3-large" in url
            assert "api-version=2024-02-01" in url

    def test_build_base_url_passthrough_embeddings_no_api_version(
        self, platform_env_vars, mock_platform_auth
    ):
        """Test build_base_url for passthrough embeddings without api_version."""
        api_config = UiPathAPIConfig(
            api_type=ApiType.EMBEDDINGS,
            routing_mode=RoutingMode.PASSTHROUGH,
            vendor_type="openai",
        )
        with patch.dict(os.environ, platform_env_vars, clear=True):
            settings = PlatformSettings()
            url = settings.build_base_url(
                model_name="text-embedding-3-large",
                api_config=api_config,
            )
            assert "embeddings" in url
            assert "text-embedding-3-large" in url
            assert "api-version" not in url

    def test_build_base_url_passthrough_embeddings_non_openai_raises(
        self, platform_env_vars, mock_platform_auth
    ):
        """Test build_base_url raises for non-OpenAI passthrough embeddings."""
        api_config = UiPathAPIConfig(
            api_type=ApiType.EMBEDDINGS,
            routing_mode=RoutingMode.PASSTHROUGH,
            vendor_type="vertexai",
        )
        with patch.dict(os.environ, platform_env_vars, clear=True):
            settings = PlatformSettings()
            with pytest.raises(ValueError, match="only supports OpenAI-compatible models"):
                settings.build_base_url(
                    model_name="gemini-embedding-001",
                    api_config=api_config,
                )

    def test_build_base_url_normalized_embeddings_raises(
        self, platform_env_vars, mock_platform_auth
    ):
        """Test build_base_url raises ValueError for normalized embeddings."""
        normalized_embeddings_config = UiPathAPIConfig(
            api_type=ApiType.EMBEDDINGS,
            routing_mode=RoutingMode.NORMALIZED,
        )
        with patch.dict(os.environ, platform_env_vars, clear=True):
            settings = PlatformSettings()
            with pytest.raises(ValueError, match="Normalized embeddings are not supported"):
                settings.build_base_url(
                    model_name="text-embedding-3-large",
                    api_config=normalized_embeddings_config,
                )

    def test_build_base_url_requires_model_name(
        self, platform_env_vars, mock_platform_auth, normalized_api_config
    ):
        """Test build_base_url raises ValueError when model_name is None."""
        with patch.dict(os.environ, platform_env_vars, clear=True):
            settings = PlatformSettings()
            with pytest.raises(ValueError, match="model_name is required"):
                settings.build_base_url(model_name=None, api_config=normalized_api_config)

    def test_build_base_url_requires_api_config(self, platform_env_vars, mock_platform_auth):
        """Test build_base_url raises ValueError when api_config is None."""
        with patch.dict(os.environ, platform_env_vars, clear=True):
            settings = PlatformSettings()
            with pytest.raises(ValueError, match="api_config is required"):
                settings.build_base_url(model_name="gpt-4o", api_config=None)

    def test_build_auth_headers_only_required_when_no_optional(
        self, platform_env_vars, mock_platform_auth
    ):
        """Test build_auth_headers with no optional tracing fields set."""
        env = {**platform_env_vars, "UIPATH_AGENTHUB_CONFIG": ""}
        with patch.dict(os.environ, env, clear=True):
            settings = PlatformSettings()
            settings.agenthub_config = ""
            settings.process_key = None
            settings.job_key = None
            headers = settings.build_auth_headers()
            assert headers == {
                "x-uipath-internal-accountid": "test-org-id",
                "x-uipath-internal-tenantid": "test-tenant-id",
            }

    def test_validation_requires_all_fields(self, mock_platform_auth):
        """Test validation fails without required fields."""
        env = {
            "UIPATH_ACCESS_TOKEN": "test-access-token",
            # Missing base_url, tenant_id, organization_id
        }
        with patch.dict(os.environ, env, clear=True):
            with pytest.raises(ValidationError):
                PlatformSettings()

    def test_validation_fails_on_expired_token(self):
        """Test validation fails when access token is expired."""
        with (
            patch(
                "uipath.llm_client.settings.platform.settings.is_token_expired",
                return_value=True,
            ),
            patch(
                "uipath.llm_client.settings.platform.settings.try_parse_access_token",
                return_value={"client_id": "test-client-id"},
            ),
        ):
            env = {
                "UIPATH_ACCESS_TOKEN": "test-access-token",
                "UIPATH_URL": "https://cloud.uipath.com/org/tenant",
                "UIPATH_TENANT_ID": "test-tenant-id",
                "UIPATH_ORGANIZATION_ID": "test-org-id",
            }
            with patch.dict(os.environ, env, clear=True):
                with pytest.raises(ValueError, match="Access token is expired"):
                    PlatformSettings()

    @pytest.mark.parametrize(
        "token",
        ["rt_abc123", "some-opaque-token", "not.a.valid.jwt"],
    )
    def test_non_jwt_token_is_accepted(self, token):
        """Non-JWT access tokens (e.g. opaque reference tokens) are accepted.

        The token may be any form; client_id is only extracted when it is a
        parseable JWT, otherwise it stays None.
        """
        env = {
            "UIPATH_ACCESS_TOKEN": token,
            "UIPATH_URL": "https://cloud.uipath.com/org/tenant",
            "UIPATH_TENANT_ID": "test-tenant-id",
            "UIPATH_ORGANIZATION_ID": "test-org-id",
        }
        with patch.dict(os.environ, env, clear=True):
            settings = PlatformSettings()
            assert settings.access_token.get_secret_value() == token
            assert settings.client_id is None

    def test_validate_byo_model_is_noop(self, platform_env_vars, mock_platform_auth):
        """Test validate_byo_model does nothing (no-op)."""
        with patch.dict(os.environ, platform_env_vars, clear=True):
            settings = PlatformSettings()
            result = settings.validate_byo_model({"modelName": "custom-model"})
            assert result is None


STICKY_SESSION = "x-uipath-llmgateway-stickysession"
STICKY_SESSION_TRANSACTION_ID = "x-uipath-llmgateway-stickysession-transactionid"
SETTINGS_MODULE = "uipath.llm_client.settings.platform.settings"


class TestPlatformStickySession:
    """The LLM Gateway sticky-session headers built from the run's id."""

    def test_job_key_is_the_transaction_id(self, platform_env_vars, mock_platform_auth):
        env = {**platform_env_vars, "UIPATH_JOB_KEY": "job-123"}
        with (
            patch.dict(os.environ, env, clear=True),
            patch(f"{SETTINGS_MODULE}.UiPathConfig") as config,
        ):
            config.licensing_context = None
            config.conversation_id = None
            headers = PlatformSettings().build_auth_headers()
        assert headers[STICKY_SESSION] == "true"
        assert headers[STICKY_SESSION_TRANSACTION_ID] == "job-123"

    def test_conversation_id_wins_over_job_key(self, platform_env_vars, mock_platform_auth):
        env = {**platform_env_vars, "UIPATH_JOB_KEY": "job-123"}
        with (
            patch.dict(os.environ, env, clear=True),
            patch(f"{SETTINGS_MODULE}.UiPathConfig") as config,
        ):
            config.licensing_context = None
            config.conversation_id = "conversation-456"
            headers = PlatformSettings().build_auth_headers()
        assert headers[STICKY_SESSION] == "true"
        assert headers[STICKY_SESSION_TRANSACTION_ID] == "conversation-456"
        assert headers["x-uipath-jobkey"] == "job-123"

    def test_no_headers_without_a_run_id(self, platform_env_vars, mock_platform_auth):
        with (
            patch.dict(os.environ, platform_env_vars, clear=True),
            patch(f"{SETTINGS_MODULE}.UiPathConfig") as config,
        ):
            config.licensing_context = None
            config.conversation_id = None
            headers = PlatformSettings().build_auth_headers()
        assert STICKY_SESSION not in headers
        assert STICKY_SESSION_TRANSACTION_ID not in headers


class TestPlatformDiscovery:
    RETIRED_MODEL = {
        "modelName": "gpt-4o-2024-05-13",
        "vendor": "OpenAi",
        "modelFamily": "OpenAi",
        "effectiveModel": "gpt-5.1-2025-11-13",
        "isDeprecated": True,
        "deprecationDetails": {
            "usageEndDate": "2026-09-30",
            "replacedBy": "gpt-5.1-2025-11-13",
        },
    }

    @pytest.fixture(autouse=True)
    def _clear_discovery_cache(self):
        UiPathBaseSettings._discovery_cache.clear()
        yield
        UiPathBaseSettings._discovery_cache.clear()

    def test_get_model_info_resolves_retired_model(self, platform_env_vars, mock_platform_auth):
        def discovery(_transport, request: Request) -> Response:
            assert request.url.path.endswith("/agenthub_/llm/api/discovery")
            retired = request.url.params.get("includeDeprecatedModels") == "true"
            return Response(200, json=[self.RETIRED_MODEL] if retired else [], request=request)

        with (
            patch.dict(os.environ, platform_env_vars, clear=True),
            patch("httpx.HTTPTransport.handle_request", autospec=True, side_effect=discovery),
        ):
            model_info = PlatformSettings().get_model_info("gpt-4o-2024-05-13")

        assert model_info["isDeprecated"] is True
        assert model_info["effectiveModel"] == "gpt-5.1-2025-11-13"


def _jwt(exp: float) -> str:
    def part(data: dict) -> str:
        return base64.urlsafe_b64encode(json.dumps(data).encode()).rstrip(b"=").decode()

    return f"{part({'alg': 'none'})}.{part({'exp': exp})}.signature"


def _platform_job_token(**kwargs):
    """Stands in for uipath-platform's get_host_access_token, which 0.3.47 adds."""
    return patch.object(platform_common, "get_host_access_token", create=True, **kwargs)


@contextmanager
def _platform_job_token_async(**kwargs):
    """Stands in for get_host_access_token_async, next to the get_host_access_token it ships with."""
    with (
        patch.object(platform_common, "get_host_access_token", create=True),
        patch.object(
            platform_common, "get_host_access_token_async", create=True, **kwargs
        ) as get_host_access_token_async,
    ):
        yield get_host_access_token_async


class TestPlatformAuthRefresh:
    """Tests for PlatformAuth token refresh logic, on a uipath-platform before 0.3.47."""

    @pytest.fixture(autouse=True)
    def clear_auth_singleton(self):
        """Clear PlatformAuth singleton before each test."""
        from uipath.llm_client.settings.utils import SingletonMeta

        SingletonMeta._instances.clear()
        yield
        SingletonMeta._instances.clear()

    @pytest.fixture(autouse=True)
    def platform_without_job_token(self):
        with (
            _platform_job_token(new=None),
            patch.object(platform_common, "get_host_access_token_async", create=True, new=None),
        ):
            yield

    async def test_job_client_caches_renewed_token_after_401(
        self, platform_env_vars, passthrough_api_config
    ):
        requests = []
        expired = False

        def handle_request(request: Request) -> Response:
            authorization = request.headers["Authorization"]
            requests.append(authorization)
            if expired and authorization == "Bearer test-access-token":
                return Response(401)
            return Response(200)

        env = {**platform_env_vars, "UIPATH_JOB_KEY": "job-1", "UIPATH_LLM_SERVICE": "agenthub"}
        with patch.dict(os.environ, env, clear=True):
            settings = PlatformSettings().model_copy(update={"agenthub_config": "agent"})
            async with UiPathHttpxAsyncClient(
                client_settings=settings,
                model_name="gpt-4o",
                api_config=passthrough_api_config,
                transport=MockTransport(handle_request),
            ) as client:
                first = await client.post("", json={"messages": []})
                os.environ["UIPATH_ACCESS_TOKEN"] = "renewed-token"
                expired = True
                second = await client.post("", json={"messages": []})
                os.environ["UIPATH_ACCESS_TOKEN"] = "later-token"
                third = await client.post("", json={"messages": []})

        assert first.status_code == second.status_code == third.status_code == 200
        assert requests == [
            "Bearer test-access-token",
            "Bearer test-access-token",
            "Bearer renewed-token",
            "Bearer renewed-token",
        ]

    def test_explicit_token_is_pinned_even_when_it_matches_job_token(self, platform_env_vars):
        env = {**platform_env_vars, "UIPATH_JOB_KEY": "job-1"}
        with patch.dict(os.environ, env, clear=True):
            job_auth = PlatformSettings().build_auth_pipeline()
            initial_token = SecretStr(env["UIPATH_ACCESS_TOKEN"])
            pinned_auth = PlatformSettings(access_token=initial_token).build_auth_pipeline()
            pinned_by_alias = PlatformSettings.model_validate(
                {"UIPATH_ACCESS_TOKEN": initial_token}
            ).build_auth_pipeline()

            os.environ["UIPATH_ACCESS_TOKEN"] = "renewed-token"
            assert job_auth is not pinned_auth
            for auth in (pinned_auth, pinned_by_alias):
                flow = auth.auth_flow(Request("GET", "https://example.com"))
                assert next(flow).headers["Authorization"] == "Bearer test-access-token"
                with pytest.raises(StopIteration):
                    flow.send(Response(401))

    def test_job_auth_does_not_follow_token_of_another_job(self, platform_env_vars):
        def handle_request(request: Request) -> Response:
            if request.headers["Authorization"] == "Bearer second-job-renewed-token":
                return Response(200)
            return Response(401)

        env = {**platform_env_vars, "UIPATH_JOB_KEY": "job-1"}
        with (
            patch.dict(os.environ, env, clear=True),
            Client(transport=MockTransport(handle_request)) as client,
        ):
            first_job = PlatformSettings().build_auth_pipeline()
            os.environ["UIPATH_JOB_KEY"] = "job-2"
            second_job = PlatformSettings().build_auth_pipeline()
            os.environ["UIPATH_ACCESS_TOKEN"] = "second-job-renewed-token"
            assert client.get("https://example.com", auth=second_job).status_code == 200
            assert client.get("https://example.com", auth=first_job).status_code == 401
            assert second_job.get_access_token() == "second-job-renewed-token"

    def test_job_401_with_unchanged_token_is_returned(self, platform_env_vars):
        env = {**platform_env_vars, "UIPATH_JOB_KEY": "job-1"}
        with patch.dict(os.environ, env, clear=True):
            auth = PlatformSettings().build_auth_pipeline()
            flow = auth.auth_flow(Request("GET", "https://example.com"))
            assert next(flow).headers["Authorization"] == "Bearer test-access-token"
            with pytest.raises(StopIteration):
                flow.send(Response(401))

    def test_in_flight_requests_can_both_retry_with_replacement(self, platform_env_vars):
        env = {**platform_env_vars, "UIPATH_JOB_KEY": "job-1"}
        with patch.dict(os.environ, env, clear=True):
            auth = PlatformSettings().build_auth_pipeline()
            first = auth.auth_flow(Request("GET", "https://example.com"))
            second = auth.auth_flow(Request("GET", "https://example.com"))
            assert next(first).headers["Authorization"] == "Bearer test-access-token"
            assert next(second).headers["Authorization"] == "Bearer test-access-token"
            os.environ["UIPATH_ACCESS_TOKEN"] = "renewed-token"
            assert first.send(Response(401)).headers["Authorization"] == "Bearer renewed-token"
            assert second.send(Response(401)).headers["Authorization"] == "Bearer renewed-token"

    def test_auth_flow_adds_bearer_token(self, platform_env_vars, mock_platform_auth):
        """Test auth_flow adds Authorization header."""
        from uipath.llm_client.settings.platform.auth import PlatformAuth

        with patch.dict(os.environ, platform_env_vars, clear=True):
            settings = PlatformSettings()
            auth = PlatformAuth(settings=settings)
            request = Request("GET", "https://example.com")
            flow = auth.auth_flow(request)
            modified_request = next(flow)
            assert "Authorization" in modified_request.headers
            assert modified_request.headers["Authorization"] == "Bearer test-access-token"

    def test_auth_flow_refreshes_on_401(self, platform_env_vars, mock_platform_auth):
        """Test auth_flow refreshes token on 401 response."""
        from uipath.llm_client.settings.platform.auth import PlatformAuth

        with patch.dict(os.environ, platform_env_vars, clear=True):
            settings = PlatformSettings()

            # Mock get_access_token to return a new token on refresh
            with patch.object(PlatformAuth, "get_access_token", return_value="initial-token"):
                auth = PlatformAuth(settings=settings)

            request = Request("GET", "https://example.com")
            flow = auth.auth_flow(request)

            # First yield - initial request
            modified_request = next(flow)
            assert "Bearer" in modified_request.headers["Authorization"]

            # Simulate 401 response
            mock_response = MagicMock(spec=Response)
            mock_response.status_code = 401

            # Mock the get_access_token method to return a new token
            with patch.object(PlatformAuth, "get_access_token", return_value="refreshed-token"):
                try:
                    retry_request = flow.send(mock_response)
                    assert retry_request.headers["Authorization"] == "Bearer refreshed-token"
                except StopIteration:
                    pass

    def test_auth_singleton_reuses_instance_for_same_settings(
        self, platform_env_vars, mock_platform_auth
    ):
        """Test that PlatformAuth reuses the same instance for identical settings."""
        from uipath.llm_client.settings.platform.auth import PlatformAuth

        with patch.dict(os.environ, platform_env_vars, clear=True):
            settings = PlatformSettings()
            auth1 = PlatformAuth(settings=settings)
            auth2 = PlatformAuth(settings=settings)
            assert auth1 is auth2

    def test_auth_creates_separate_instances_for_different_settings(
        self, platform_env_vars, mock_platform_auth
    ):
        """Test that PlatformAuth creates separate instances for different credentials."""
        from uipath.llm_client.settings.platform.auth import PlatformAuth

        env1 = {**platform_env_vars, "UIPATH_ACCESS_TOKEN": "token-x"}
        env2 = {**platform_env_vars, "UIPATH_ACCESS_TOKEN": "token-y"}
        with patch.dict(os.environ, env1, clear=True):
            settings1 = PlatformSettings()
        with patch.dict(os.environ, env2, clear=True):
            settings2 = PlatformSettings()
        auth1 = PlatformAuth(settings=settings1)
        auth2 = PlatformAuth(settings=settings2)
        assert auth1 is not auth2


class TestPlatformAuthJobToken:
    """A client built from a job's environment sends the job's current token."""

    @pytest.fixture(autouse=True)
    def clear_auth_singleton(self):
        from uipath.llm_client.settings.utils import SingletonMeta

        SingletonMeta._instances.clear()
        yield
        SingletonMeta._instances.clear()

    @pytest.fixture
    def job_env(self, platform_env_vars):
        env = {**platform_env_vars, "UIPATH_JOB_KEY": "job-1"}
        with patch.dict(os.environ, env, clear=True):
            yield env

    def test_each_request_sends_the_jobs_current_token(self, job_env):
        sent = []

        def handle_request(request: Request) -> Response:
            sent.append(request.headers["Authorization"])
            return Response(200)

        with _platform_job_token(side_effect=["host-1", "host-2"]):
            auth = PlatformSettings().build_auth_pipeline()
            with Client(transport=MockTransport(handle_request), auth=auth) as client:
                client.get("https://example.com")
                client.get("https://example.com")

        assert sent == ["Bearer host-1", "Bearer host-2"]

    async def test_async_requests_get_the_jobs_token_without_the_blocking_call(self, job_env):
        sent = []

        def handle_request(request: Request) -> Response:
            sent.append(request.headers["Authorization"])
            return Response(200)

        with (
            _platform_job_token_async(new=AsyncMock(side_effect=["host-1", "host-2"])),
            _platform_job_token() as get_host_access_token,
        ):
            auth = PlatformSettings().build_auth_pipeline()
            async with AsyncClient(transport=MockTransport(handle_request), auth=auth) as client:
                await client.get("https://example.com")
                await client.get("https://example.com")

        assert sent == ["Bearer host-1", "Bearer host-2"]
        get_host_access_token.assert_not_called()

    def test_401_retries_once_with_a_different_job_token(self, job_env):
        def handle_request(request: Request) -> Response:
            return Response(401 if request.headers["Authorization"] == "Bearer host-1" else 200)

        with _platform_job_token(side_effect=["host-1", "host-2"]):
            auth = PlatformSettings().build_auth_pipeline()
            with Client(transport=MockTransport(handle_request), auth=auth) as client:
                assert client.get("https://example.com").status_code == 200

    def test_401_without_a_different_job_token_is_returned(self, job_env):
        with _platform_job_token(return_value="host-1") as get_host_access_token:
            auth = PlatformSettings().build_auth_pipeline()
            flow = auth.auth_flow(Request("GET", "https://example.com"))
            assert next(flow).headers["Authorization"] == "Bearer host-1"
            with pytest.raises(StopIteration):
                flow.send(Response(401))

        assert get_host_access_token.call_count == 2

    def test_a_failed_call_sends_the_token_the_client_holds(self, job_env, caplog):
        with _platform_job_token(side_effect=TimeoutError("no answer")):
            auth = PlatformSettings().build_auth_pipeline()
            flow = auth.auth_flow(Request("GET", "https://example.com"))
            assert next(flow).headers["Authorization"] == "Bearer test-access-token"

        assert caplog.records == []

    def test_a_failed_call_after_an_answer_sends_that_answer(self, job_env):
        sent = []

        def handle_request(request: Request) -> Response:
            sent.append(request.headers["Authorization"])
            return Response(200)

        with _platform_job_token(side_effect=["host-1", RuntimeError("paused")]):
            auth = PlatformSettings().build_auth_pipeline()
            with Client(transport=MockTransport(handle_request), auth=auth) as client:
                client.get("https://example.com")
                client.get("https://example.com")

        assert sent == ["Bearer host-1", "Bearer host-1"]

    def test_401_while_the_host_fails_is_returned_without_the_starting_token(self, job_env):
        sent = []

        def handle_request(request: Request) -> Response:
            sent.append(request.headers["Authorization"])
            return Response(200 if len(sent) == 1 else 401)

        with _platform_job_token(
            side_effect=["host-1", RuntimeError("paused"), RuntimeError("paused")]
        ):
            auth = PlatformSettings().build_auth_pipeline()
            with Client(transport=MockTransport(handle_request), auth=auth) as client:
                client.get("https://example.com")
                assert client.get("https://example.com").status_code == 401

        assert sent == ["Bearer host-1", "Bearer host-1"]
        assert auth.get_access_token() == "host-1"

    def test_401_when_asking_again_fails_is_returned(self, job_env):
        sent = []

        def handle_request(request: Request) -> Response:
            sent.append(request.headers["Authorization"])
            return Response(401)

        with _platform_job_token(side_effect=["host-1", TimeoutError("no answer")]):
            auth = PlatformSettings().build_auth_pipeline()
            with Client(transport=MockTransport(handle_request), auth=auth) as client:
                assert client.get("https://example.com").status_code == 401

        assert sent == ["Bearer host-1"]

    def test_401_after_a_failed_call_asks_the_host_again(self, job_env):
        def handle_request(request: Request) -> Response:
            return Response(200 if request.headers["Authorization"] == "Bearer host-2" else 401)

        with _platform_job_token(
            side_effect=[TimeoutError("no answer"), "host-2"]
        ) as get_host_access_token:
            auth = PlatformSettings().build_auth_pipeline()
            with Client(transport=MockTransport(handle_request), auth=auth) as client:
                assert client.get("https://example.com").status_code == 200

        assert get_host_access_token.call_count == 2

    async def test_async_401_retries_once_with_a_different_job_token(self, job_env):
        def handle_request(request: Request) -> Response:
            return Response(401 if request.headers["Authorization"] == "Bearer host-1" else 200)

        with _platform_job_token_async(new=AsyncMock(side_effect=["host-1", "host-2"])):
            auth = PlatformSettings().build_auth_pipeline()
            async with AsyncClient(transport=MockTransport(handle_request), auth=auth) as client:
                assert (await client.get("https://example.com")).status_code == 200

    async def test_async_401_without_a_different_job_token_is_returned(self, job_env):
        sent = []

        def handle_request(request: Request) -> Response:
            sent.append(request.headers["Authorization"])
            return Response(401)

        with _platform_job_token_async(new=AsyncMock(return_value="host-1")):
            auth = PlatformSettings().build_auth_pipeline()
            async with AsyncClient(transport=MockTransport(handle_request), auth=auth) as client:
                assert (await client.get("https://example.com")).status_code == 401

        assert sent == ["Bearer host-1"]

    async def test_async_401_when_asking_again_fails_is_returned(self, job_env):
        sent = []

        def handle_request(request: Request) -> Response:
            sent.append(request.headers["Authorization"])
            return Response(401)

        with _platform_job_token_async(
            new=AsyncMock(side_effect=["host-1", TimeoutError("no answer")])
        ):
            auth = PlatformSettings().build_auth_pipeline()
            async with AsyncClient(transport=MockTransport(handle_request), auth=auth) as client:
                assert (await client.get("https://example.com")).status_code == 401

        assert sent == ["Bearer host-1"]

    async def test_async_401_after_a_failed_call_asks_the_host_again(self, job_env):
        def handle_request(request: Request) -> Response:
            return Response(200 if request.headers["Authorization"] == "Bearer host-2" else 401)

        with _platform_job_token_async(
            new=AsyncMock(side_effect=[TimeoutError("no answer"), "host-2"])
        ) as get_host_access_token_async:
            auth = PlatformSettings().build_auth_pipeline()
            async with AsyncClient(transport=MockTransport(handle_request), auth=auth) as client:
                assert (await client.get("https://example.com")).status_code == 200

        assert get_host_access_token_async.call_count == 2

    async def test_async_failed_call_sends_the_token_the_client_holds(self, job_env, caplog):
        sent = []

        def handle_request(request: Request) -> Response:
            sent.append(request.headers["Authorization"])
            return Response(200)

        with _platform_job_token_async(new=AsyncMock(side_effect=TimeoutError("no answer"))):
            auth = PlatformSettings().build_auth_pipeline()
            async with AsyncClient(transport=MockTransport(handle_request), auth=auth) as client:
                await client.get("https://example.com")

        assert sent == ["Bearer test-access-token"]
        assert caplog.records == []

    async def test_async_failed_call_after_an_answer_sends_that_answer(self, job_env):
        sent = []

        def handle_request(request: Request) -> Response:
            sent.append(request.headers["Authorization"])
            return Response(200)

        with _platform_job_token_async(
            new=AsyncMock(side_effect=["host-1", RuntimeError("paused")])
        ):
            auth = PlatformSettings().build_auth_pipeline()
            async with AsyncClient(transport=MockTransport(handle_request), auth=auth) as client:
                await client.get("https://example.com")
                await client.get("https://example.com")

        assert sent == ["Bearer host-1", "Bearer host-1"]

    async def test_async_401_while_the_host_fails_is_returned_without_the_starting_token(
        self, job_env
    ):
        sent = []

        def handle_request(request: Request) -> Response:
            sent.append(request.headers["Authorization"])
            return Response(200 if len(sent) == 1 else 401)

        with _platform_job_token_async(
            new=AsyncMock(side_effect=["host-1", RuntimeError("paused"), RuntimeError("paused")])
        ):
            auth = PlatformSettings().build_auth_pipeline()
            async with AsyncClient(transport=MockTransport(handle_request), auth=auth) as client:
                await client.get("https://example.com")
                assert (await client.get("https://example.com")).status_code == 401

        assert sent == ["Bearer host-1", "Bearer host-1"]
        assert auth.get_access_token() == "host-1"

    def test_without_a_host_the_client_sends_its_own_token(self, job_env, monkeypatch):
        monkeypatch.setenv("UNATTENDED_USER_ACCESS_TOKEN", "unattended-token")
        sent = []

        def handle_request(request: Request) -> Response:
            sent.append(request.headers["Authorization"])
            return Response(200)

        with _platform_job_token(return_value=None):
            auth = PlatformSettings().build_auth_pipeline()
            with Client(transport=MockTransport(handle_request), auth=auth) as client:
                client.get("https://example.com")

        assert sent == ["Bearer test-access-token"]

    async def test_async_without_a_host_the_client_sends_its_own_token(self, job_env, monkeypatch):
        monkeypatch.setenv("UNATTENDED_USER_ACCESS_TOKEN", "unattended-token")
        sent = []

        def handle_request(request: Request) -> Response:
            sent.append(request.headers["Authorization"])
            return Response(200)

        with _platform_job_token_async(new=AsyncMock(return_value=None)):
            auth = PlatformSettings().build_auth_pipeline()
            async with AsyncClient(transport=MockTransport(handle_request), auth=auth) as client:
                await client.get("https://example.com")

        assert sent == ["Bearer test-access-token"]

    def test_the_hosts_answer_is_sent_when_the_environment_holds_it_too(self, job_env, monkeypatch):
        monkeypatch.setenv("UNATTENDED_USER_ACCESS_TOKEN", "unattended-token")
        sent = []

        def handle_request(request: Request) -> Response:
            sent.append(request.headers["Authorization"])
            return Response(200)

        with _platform_job_token(return_value="unattended-token"):
            auth = PlatformSettings().build_auth_pipeline()
            with Client(transport=MockTransport(handle_request), auth=auth) as client:
                client.get("https://example.com")

        assert sent == ["Bearer unattended-token"]

    async def test_async_the_hosts_answer_is_sent_when_the_environment_holds_it_too(
        self, job_env, monkeypatch
    ):
        monkeypatch.setenv("UNATTENDED_USER_ACCESS_TOKEN", "unattended-token")
        sent = []

        def handle_request(request: Request) -> Response:
            sent.append(request.headers["Authorization"])
            return Response(200)

        with _platform_job_token_async(new=AsyncMock(return_value="unattended-token")):
            auth = PlatformSettings().build_auth_pipeline()
            async with AsyncClient(transport=MockTransport(handle_request), auth=auth) as client:
                await client.get("https://example.com")

        assert sent == ["Bearer unattended-token"]

    def test_without_a_host_a_401_takes_a_renewed_environment_token(self, job_env, monkeypatch):
        sent = []

        def handle_request(request: Request) -> Response:
            sent.append(request.headers["Authorization"])
            return Response(
                200 if request.headers["Authorization"] == "Bearer renewed-token" else 401
            )

        with _platform_job_token(return_value=None):
            auth = PlatformSettings().build_auth_pipeline()
            monkeypatch.setenv("UIPATH_ACCESS_TOKEN", "renewed-token")
            with Client(transport=MockTransport(handle_request), auth=auth) as client:
                assert client.get("https://example.com").status_code == 200

        assert sent == ["Bearer test-access-token", "Bearer renewed-token"]

    def test_pinned_tokens_and_other_jobs_tokens_stay_as_they_are(self, job_env, monkeypatch):
        with _platform_job_token(return_value="host-1") as get_host_access_token:
            pinned = PlatformSettings(
                access_token=SecretStr(job_env["UIPATH_ACCESS_TOKEN"])
            ).build_auth_pipeline()
            first_job = PlatformSettings().build_auth_pipeline()
            monkeypatch.setenv("UIPATH_JOB_KEY", "job-2")
            for auth in (pinned, first_job):
                flow = auth.auth_flow(Request("GET", "https://example.com"))
                assert next(flow).headers["Authorization"] == "Bearer test-access-token"

        get_host_access_token.assert_not_called()


class TestPlatformAuthJobSwitch:
    """An answer that arrives after the process started another job is dropped."""

    @pytest.fixture(autouse=True)
    def clear_auth_singleton(self):
        from uipath.llm_client.settings.utils import SingletonMeta

        SingletonMeta._instances.clear()
        yield
        SingletonMeta._instances.clear()

    @pytest.fixture
    def job_env(self, platform_env_vars):
        env = {**platform_env_vars, "UIPATH_JOB_KEY": "job-1"}
        with patch.dict(os.environ, env, clear=True):
            yield env

    def test_a_sync_request_sends_the_token_it_held(self, job_env, monkeypatch):
        sent = []

        def handle_request(request: Request) -> Response:
            sent.append(request.headers["Authorization"])
            return Response(200)

        def switch_jobs() -> str:
            monkeypatch.setenv("UIPATH_JOB_KEY", "job-2")
            return "job-2-token"

        with _platform_job_token(side_effect=switch_jobs):
            auth = PlatformSettings().build_auth_pipeline()
            with Client(transport=MockTransport(handle_request), auth=auth) as client:
                client.get("https://example.com")

        assert sent == ["Bearer test-access-token"]
        assert auth.get_access_token() == "test-access-token"

    async def test_an_async_request_sends_the_token_it_held(self, job_env, monkeypatch):
        sent = []

        def handle_request(request: Request) -> Response:
            sent.append(request.headers["Authorization"])
            return Response(200)

        async def switch_jobs() -> str:
            monkeypatch.setenv("UIPATH_JOB_KEY", "job-2")
            return "job-2-token"

        with _platform_job_token_async(new=switch_jobs):
            auth = PlatformSettings().build_auth_pipeline()
            async with AsyncClient(transport=MockTransport(handle_request), auth=auth) as client:
                await client.get("https://example.com")

        assert sent == ["Bearer test-access-token"]
        assert auth.get_access_token() == "test-access-token"


class TestPlatformSettingsJobToken:
    """A job's expired environment token passes validation when uipath-platform can report the job's current token."""

    @pytest.fixture
    def expired_job_env(self, platform_env_vars):
        env = {
            **platform_env_vars,
            "UIPATH_JOB_KEY": "job-1",
            "UIPATH_ACCESS_TOKEN": _jwt(time.time() - 60),
        }
        with patch.dict(os.environ, env, clear=True):
            yield env

    def test_passes_without_asking_the_host(self, expired_job_env):
        with _platform_job_token() as get_host_access_token:
            settings = PlatformSettings()

        assert settings._environment_token_job_key == "job-1"
        get_host_access_token.assert_not_called()

    def test_passes_again_when_pydantic_validates_it_again(self, expired_job_env):
        class Outer(BaseModel):
            settings: PlatformSettings

        with _platform_job_token():
            settings = PlatformSettings()

            assert PlatformSettings.model_validate(settings) is settings
            assert Outer(settings=settings).settings is settings
            assert PlatformSettings.model_validate({})._environment_token_job_key == "job-1"

    def test_without_a_host_passes_and_the_server_rejects_the_token(
        self, expired_job_env, monkeypatch
    ):
        from uipath.llm_client.settings.utils import SingletonMeta

        SingletonMeta._instances.clear()
        monkeypatch.setenv("UNATTENDED_USER_ACCESS_TOKEN", _jwt(time.time() + 3600))
        sent = []

        def handle_request(request: Request) -> Response:
            sent.append(request.headers["Authorization"])
            return Response(401)

        with _platform_job_token(return_value=None):
            auth = PlatformSettings().build_auth_pipeline()
            with Client(transport=MockTransport(handle_request), auth=auth) as client:
                assert client.get("https://example.com").status_code == 401

        assert sent == [f"Bearer {expired_job_env['UIPATH_ACCESS_TOKEN']}"]

    def test_fails_on_a_uipath_platform_that_cannot_tell(self, expired_job_env):
        with _platform_job_token(new=None):
            with pytest.raises(ValidationError, match="Access token is expired"):
                PlatformSettings()

    def test_an_explicit_expired_token_fails(self, expired_job_env):
        with _platform_job_token(return_value=_jwt(time.time() + 3600)) as get_host_access_token:
            with pytest.raises(ValidationError, match="Access token is expired"):
                PlatformSettings(access_token=SecretStr(expired_job_env["UIPATH_ACCESS_TOKEN"]))

        get_host_access_token.assert_not_called()

    def test_settings_with_a_refresh_token_fail_as_before(self, expired_job_env):
        with (
            _platform_job_token(),
            patch.dict(os.environ, {"UIPATH_REFRESH_TOKEN": "refresh-token"}),
        ):
            with pytest.raises(ValidationError, match="Access token is expired"):
                PlatformSettings()
