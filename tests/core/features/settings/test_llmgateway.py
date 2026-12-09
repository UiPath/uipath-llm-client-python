"""Tests for LLMGatewaySettings."""

import os
from unittest.mock import MagicMock, patch

import pytest
from httpx import Client, Request, Response

from uipath.llm_client.settings import LLMGatewaySettings, UiPathAPIConfig
from uipath.llm_client.settings.base import UiPathBaseSettings
from uipath.llm_client.settings.constants import ApiType, RoutingMode
from uipath.llm_client.utils.exceptions import (
    ModelNotFoundError,
    UiPathAPIError,
    UiPathAuthenticationError,
)


def _discovery_response(models: list[dict]) -> MagicMock:
    response = MagicMock()
    response.is_error = False
    response.json.return_value = models
    return response


class TestLLMGatewaySettings:
    """Tests for LLMGatewaySettings."""

    @pytest.fixture(autouse=True)
    def _clear_discovery_cache(self):
        UiPathBaseSettings._discovery_cache.clear()

    def test_build_base_url_passthrough(self, llmgw_env_vars, passthrough_api_config):
        """Test build_base_url for passthrough mode."""
        with patch.dict(os.environ, llmgw_env_vars, clear=True):
            settings = LLMGatewaySettings()
            url = settings.build_base_url(
                model_name="gpt-4o",
                api_config=passthrough_api_config,
            )
            assert "test-org-id" in url
            assert "test-tenant-id" in url
            assert "llmgateway_/api/raw/vendor/openai/model/gpt-4o/completions" in url

    def test_build_base_url_passthrough_decisions(self, llmgw_env_vars):
        """Test build_base_url for the passthrough decisions route."""
        api_config = UiPathAPIConfig(
            api_type=ApiType.DECISIONS,
            routing_mode=RoutingMode.PASSTHROUGH,
            vendor_type="openai",
        )
        with patch.dict(os.environ, llmgw_env_vars, clear=True):
            settings = LLMGatewaySettings()
            url = settings.build_base_url(model_name="gpt-6-luna", api_config=api_config)
            assert url.endswith(
                "test-org-id/test-tenant-id/llmgateway_/api/raw/vendor/openai/model/gpt-6-luna/decisions"
            )

    def test_build_base_url_passthrough_sends_model_name_as_is_by_default(
        self, llmgw_env_vars, passthrough_api_config
    ):
        """Without encode_model_name the model goes into the path unchanged."""
        with patch.dict(os.environ, llmgw_env_vars, clear=True):
            settings = LLMGatewaySettings()
            url = settings.build_base_url(
                model_name="qwen/qwen3.8-27b", api_config=passthrough_api_config
            )
            assert url.endswith(
                "llmgateway_/api/raw/vendor/openai/model/qwen/qwen3.8-27b/completions"
            )

    def test_build_base_url_passthrough_encodes_slash_in_model_name(
        self, llmgw_env_vars, passthrough_api_config
    ):
        """With encode_model_name a model name containing '/' is sent as one encoded path segment."""
        with patch.dict(os.environ, llmgw_env_vars, clear=True):
            settings = LLMGatewaySettings(encode_model_name=True)
            url = settings.build_base_url(
                model_name="qwen/qwen3.8-27b", api_config=passthrough_api_config
            )
            assert url.endswith(
                "llmgateway_/api/raw/vendor/openai/model/qwen%2Fqwen3.8-27b/completions"
            )

    def test_build_base_url_passthrough_encodes_model_name_when_the_env_var_is_set(
        self, llmgw_env_vars, passthrough_api_config
    ):
        """UIPATH_LLM_ENCODE_MODEL_NAME turns encoding on."""
        with patch.dict(
            os.environ, {**llmgw_env_vars, "UIPATH_LLM_ENCODE_MODEL_NAME": "true"}, clear=True
        ):
            settings = LLMGatewaySettings()
            url = settings.build_base_url(
                model_name="qwen/qwen3.8-27b", api_config=passthrough_api_config
            )
            assert url.endswith(
                "llmgateway_/api/raw/vendor/openai/model/qwen%2Fqwen3.8-27b/completions"
            )

    @pytest.mark.parametrize(
        ("vendor", "model_name", "segment"),
        [
            (
                "awsbedrock",
                "anthropic.claude-sonnet-4-5-20250929-v1:0",
                "anthropic.claude-sonnet-4-5-20250929-v1:0",
            ),
            ("vertexai", "claude-sonnet-4-5@20250929", "claude-sonnet-4-5@20250929"),
            ("openai", "a-._~!$&'()*+,;=:@b", "a-._~!$&'()*+,;=:@b"),
            ("openai", "a/b?c#d[e]f%g h", "a%2Fb%3Fc%23d%5Be%5Df%25g%20h"),
        ],
    )
    def test_build_base_url_passthrough_encodes_only_what_a_path_segment_cannot_hold(
        self, llmgw_env_vars, vendor, model_name, segment
    ):
        """Characters a path segment allows stay as they are, so Bedrock and Vertex IDs are unchanged."""
        api_config = UiPathAPIConfig(
            api_type=ApiType.COMPLETIONS,
            routing_mode=RoutingMode.PASSTHROUGH,
            vendor_type=vendor,
        )
        with patch.dict(os.environ, llmgw_env_vars, clear=True):
            settings = LLMGatewaySettings(encode_model_name=True)
            url = settings.build_base_url(model_name=model_name, api_config=api_config)
            assert url.endswith(f"llmgateway_/api/raw/vendor/{vendor}/model/{segment}/completions")

    def test_build_base_url_normalized(self, llmgw_env_vars, normalized_api_config):
        """Test build_base_url for normalized mode."""
        with patch.dict(os.environ, llmgw_env_vars, clear=True):
            settings = LLMGatewaySettings()
            url = settings.build_base_url(
                model_name="gpt-4o",
                api_config=normalized_api_config,
            )
            assert "llmgateway_/api/chat/completions" in url

    def test_build_base_url_embeddings(self, llmgw_env_vars, embeddings_api_config):
        """Test build_base_url for embeddings."""
        with patch.dict(os.environ, llmgw_env_vars, clear=True):
            settings = LLMGatewaySettings()
            url = settings.build_base_url(
                model_name="text-embedding-3-large",
                api_config=embeddings_api_config,
            )
            assert "embeddings" in url
            assert "vertexai" in url

    def test_build_auth_headers_required_fields(self, llmgw_env_vars):
        """Test build_auth_headers includes required tracking headers."""
        with patch.dict(os.environ, llmgw_env_vars, clear=True):
            settings = LLMGatewaySettings()
            headers = settings.build_auth_headers()
            assert headers["X-UiPath-LlmGateway-RequestingProduct"] == "test-product"
            assert headers["X-UiPath-LlmGateway-RequestingFeature"] == "test-feature"

    def test_build_auth_headers_optional_fields(self, llmgw_env_vars):
        """Test build_auth_headers includes optional tracking headers when set."""
        env = {
            **llmgw_env_vars,
            "LLMGW_SEMANTIC_USER_ID": "test-user",
            "LLMGW_ACTION_ID": "test-action",
        }
        with patch.dict(os.environ, env, clear=True):
            settings = LLMGatewaySettings()
            headers = settings.build_auth_headers()
            assert headers["X-UiPath-LlmGateway-UserId"] == "test-user"
            assert headers["X-UiPath-LlmGateway-ActionId"] == "test-action"

    def test_build_auth_pipeline_returns_auth(self, llmgw_env_vars):
        """Test build_auth_pipeline returns an Auth instance."""
        from httpx import Auth

        with patch.dict(os.environ, llmgw_env_vars, clear=True):
            settings = LLMGatewaySettings()
            auth = settings.build_auth_pipeline()
            assert isinstance(auth, Auth)

    def test_build_auth_pipeline_with_access_token(self, llmgw_env_vars):
        """Test auth pipeline uses access_token when provided."""
        from uipath.llm_client.settings.llmgateway.auth import LLMGatewayS2SAuth

        with patch.dict(os.environ, llmgw_env_vars, clear=True):
            settings = LLMGatewaySettings()
            auth = settings.build_auth_pipeline()
            assert isinstance(auth, LLMGatewayS2SAuth)
            assert auth.access_token == "test-access-token"

    def test_validation_requires_auth_credentials(self):
        """Test validation fails without access_token or S2S credentials."""
        env = {
            "LLMGW_URL": "https://cloud.uipath.com",
            "LLMGW_SEMANTIC_ORG_ID": "test-org-id",
            "LLMGW_SEMANTIC_TENANT_ID": "test-tenant-id",
            "LLMGW_REQUESTING_PRODUCT": "test-product",
            "LLMGW_REQUESTING_FEATURE": "test-feature",
        }
        with patch.dict(os.environ, env, clear=True):
            with pytest.raises(ValueError, match="Either access_token or both client_id"):
                LLMGatewaySettings()

    def test_get_available_models(self, llmgw_env_vars):
        """Test get_available_models returns a list of models on success."""
        with patch.dict(os.environ, llmgw_env_vars, clear=True):
            settings = LLMGatewaySettings()

            mock_response = MagicMock()
            mock_response.is_error = False
            mock_response.json.return_value = [
                {"modelName": "gpt-4o", "vendor": "openai"},
                {"modelName": "claude-3-opus", "vendor": "anthropic"},
            ]

            with patch.object(Client, "get", return_value=mock_response):
                models = settings.get_available_models()
                assert isinstance(models, list)
                assert len(models) == 2

    def test_get_available_models_raises_on_http_error(self, llmgw_env_vars):
        """Test get_available_models raises UiPathAPIError on bad request / server error."""
        with patch.dict(os.environ, llmgw_env_vars, clear=True):
            settings = LLMGatewaySettings()

            mock_response = MagicMock()
            mock_response.is_error = True
            mock_response.status_code = 500
            mock_response.reason_phrase = "Internal Server Error"
            mock_response.json.return_value = {"error": "Something went wrong"}
            mock_response.request = MagicMock()
            mock_response.text = ""

            with patch.object(Client, "get", return_value=mock_response):
                with pytest.raises(UiPathAPIError) as exc_info:
                    settings.get_available_models()
                assert exc_info.value.status_code == 500

    def test_get_available_models_raises_on_unauthorized(self, llmgw_env_vars):
        """Test get_available_models raises UiPathAuthenticationError on 401."""
        with patch.dict(os.environ, llmgw_env_vars, clear=True):
            settings = LLMGatewaySettings()

            mock_response = MagicMock()
            mock_response.is_error = True
            mock_response.status_code = 401
            mock_response.reason_phrase = "Unauthorized"
            mock_response.json.return_value = {}
            mock_response.request = MagicMock()
            mock_response.text = ""

            with patch.object(Client, "get", return_value=mock_response):
                with pytest.raises(UiPathAuthenticationError) as exc_info:
                    settings.get_available_models()
                assert exc_info.value.status_code == 401


class TestLLMGatewayServiceUrlOverride:
    """Tests for UIPATH_SERVICE_URL_LLMGATEWAY."""

    LOCAL = "http://localhost:7091"

    def test_urls_unchanged_without_override(self, llmgw_env_vars, passthrough_api_config):
        with patch.dict(os.environ, llmgw_env_vars, clear=True):
            settings = LLMGatewaySettings()
            url = settings.build_base_url(model_name="gpt-4o", api_config=passthrough_api_config)

        assert url == (
            "https://cloud.uipath.com/test-org-id/test-tenant-id/"
            "llmgateway_/api/raw/vendor/openai/model/gpt-4o/completions"
        )

    def test_override_redirects_passthrough_url(self, llmgw_env_vars, passthrough_api_config):
        env = {**llmgw_env_vars, "UIPATH_SERVICE_URL_LLMGATEWAY": self.LOCAL}
        with patch.dict(os.environ, env, clear=True):
            settings = LLMGatewaySettings()
            url = settings.build_base_url(model_name="gpt-4o", api_config=passthrough_api_config)

        assert url == f"{self.LOCAL}/api/raw/vendor/openai/model/gpt-4o/completions"

    def test_override_redirects_normalized_url(self, llmgw_env_vars, normalized_api_config):
        env = {**llmgw_env_vars, "UIPATH_SERVICE_URL_LLMGATEWAY": self.LOCAL}
        with patch.dict(os.environ, env, clear=True):
            settings = LLMGatewaySettings()
            url = settings.build_base_url(model_name="gpt-4o", api_config=normalized_api_config)

        assert url == f"{self.LOCAL}/api/chat/completions"

    def test_override_redirects_discovery_url(self, llmgw_env_vars):
        UiPathBaseSettings._discovery_cache.clear()
        env = {**llmgw_env_vars, "UIPATH_SERVICE_URL_LLMGATEWAY": self.LOCAL}
        mock_response = MagicMock()
        mock_response.is_error = False
        mock_response.json.return_value = []

        with patch.dict(os.environ, env, clear=True):
            settings = LLMGatewaySettings()
            with patch.object(Client, "get", return_value=mock_response) as mock_get:
                settings.get_available_models(refresh=True)

        assert mock_get.call_args.args[0] == f"{self.LOCAL}/api/discovery"

    def test_override_and_cloud_do_not_share_discovery_cache(self, llmgw_env_vars):
        UiPathBaseSettings._discovery_cache.clear()
        mock_response = MagicMock()
        mock_response.is_error = False
        mock_response.json.return_value = []

        with patch.object(Client, "get", return_value=mock_response) as mock_get:
            with patch.dict(os.environ, llmgw_env_vars, clear=True):
                LLMGatewaySettings().get_available_models()
            env = {**llmgw_env_vars, "UIPATH_SERVICE_URL_LLMGATEWAY": self.LOCAL}
            with patch.dict(os.environ, env, clear=True):
                LLMGatewaySettings().get_available_models()

        assert [c.args[0] for c in mock_get.call_args_list] == [
            "https://cloud.uipath.com/test-org-id/test-tenant-id/llmgateway_/api/discovery",
            f"{self.LOCAL}/api/discovery",
        ]

    def test_unrelated_service_override_is_ignored(self, llmgw_env_vars, passthrough_api_config):
        env = {**llmgw_env_vars, "UIPATH_SERVICE_URL_AGENTHUB": self.LOCAL}
        with patch.dict(os.environ, env, clear=True):
            settings = LLMGatewaySettings()
            url = settings.build_base_url(model_name="gpt-4o", api_config=passthrough_api_config)

        assert "localhost" not in url
        assert url.startswith("https://cloud.uipath.com/test-org-id/test-tenant-id/llmgateway_/")

    def test_s2s_token_is_still_minted_at_base_url(self, llmgw_s2s_env_vars):
        """A standalone gateway has no identity_ endpoint."""
        from uipath.llm_client.settings.llmgateway.auth import LLMGatewayS2SAuth

        env = {**llmgw_s2s_env_vars, "UIPATH_SERVICE_URL_LLMGATEWAY": self.LOCAL}
        mock_response = MagicMock()
        mock_response.is_error = False
        mock_response.json.return_value = {"access_token": "s2s-token-value"}

        with patch.dict(os.environ, env, clear=True):
            settings = LLMGatewaySettings()
            with patch.object(Client, "post", return_value=mock_response) as mock_post:
                auth = LLMGatewayS2SAuth(settings=settings)

        assert auth.access_token == "s2s-token-value"
        assert mock_post.call_args.args[0] == "https://cloud.uipath.com/identity_/connect/token"


class TestLLMGatewayAuthRefresh:
    """Tests for LLMGatewayS2SAuth token refresh logic."""

    def test_auth_flow_adds_bearer_token(self, llmgw_env_vars):
        """Test auth_flow adds Authorization header."""
        from uipath.llm_client.settings.llmgateway.auth import LLMGatewayS2SAuth

        with patch.dict(os.environ, llmgw_env_vars, clear=True):
            settings = LLMGatewaySettings()
            auth = LLMGatewayS2SAuth(settings=settings)
            request = Request("GET", "https://example.com")
            flow = auth.auth_flow(request)
            modified_request = next(flow)
            assert "Authorization" in modified_request.headers
            assert modified_request.headers["Authorization"] == "Bearer test-access-token"

    def test_auth_flow_refreshes_on_401(self, llmgw_s2s_env_vars):
        """Test auth_flow refreshes token on 401 response."""
        from uipath.llm_client.settings.llmgateway.auth import LLMGatewayS2SAuth

        with patch.dict(os.environ, llmgw_s2s_env_vars, clear=True):
            settings = LLMGatewaySettings()

            # Mock the token retrieval
            with patch.object(
                LLMGatewayS2SAuth, "get_llmgw_token", return_value="new-token"
            ) as mock_get_token:
                auth = LLMGatewayS2SAuth(settings=settings)
                # First call is during __init__
                mock_get_token.assert_called_once()
                mock_get_token.reset_mock()

                request = Request("GET", "https://example.com")
                flow = auth.auth_flow(request)

                # First yield - initial request
                modified_request = next(flow)
                assert modified_request.headers["Authorization"] == "Bearer new-token"

                # Simulate 401 response
                mock_response = MagicMock(spec=Response)
                mock_response.status_code = 401

                # Send 401 response and get retry request
                mock_get_token.return_value = "refreshed-token"
                try:
                    retry_request = flow.send(mock_response)
                    assert retry_request.headers["Authorization"] == "Bearer refreshed-token"
                    mock_get_token.assert_called_once()
                except StopIteration:
                    pass

    def test_auth_singleton_reuses_instance_for_same_settings(self, llmgw_env_vars):
        """Test that LLMGatewayS2SAuth reuses the same instance for identical settings."""
        from uipath.llm_client.settings.llmgateway.auth import LLMGatewayS2SAuth

        with patch.dict(os.environ, llmgw_env_vars, clear=True):
            settings = LLMGatewaySettings()
            auth1 = LLMGatewayS2SAuth(settings=settings)
            auth2 = LLMGatewayS2SAuth(settings=settings)
            assert auth1 is auth2

    def test_auth_creates_separate_instances_for_different_settings(self, llmgw_env_vars):
        """Test that LLMGatewayS2SAuth creates separate instances for different credentials."""
        from uipath.llm_client.settings.llmgateway.auth import LLMGatewayS2SAuth

        env1 = {**llmgw_env_vars, "LLMGW_CLIENT_ID": "id-a", "LLMGW_CLIENT_SECRET": "secret-a"}
        env2 = {**llmgw_env_vars, "LLMGW_CLIENT_ID": "id-b", "LLMGW_CLIENT_SECRET": "secret-b"}
        with patch.dict(os.environ, env1, clear=True):
            settings1 = LLMGatewaySettings()
        with patch.dict(os.environ, env2, clear=True):
            settings2 = LLMGatewaySettings()
        auth1 = LLMGatewayS2SAuth(settings=settings1)
        auth2 = LLMGatewayS2SAuth(settings=settings2)
        assert auth1 is not auth2


class TestLLMGatewayS2STokenAcquisition:
    """Tests for LLMGatewayS2SAuth.get_llmgw_token."""

    def test_s2s_token_success(self, llmgw_s2s_env_vars):
        from uipath.llm_client.settings.llmgateway.auth import LLMGatewayS2SAuth

        mock_response = MagicMock()
        mock_response.is_client_error = False
        mock_response.is_error = False
        mock_response.json.return_value = {"access_token": "s2s-token-value"}

        with patch.dict(os.environ, llmgw_s2s_env_vars, clear=True):
            settings = LLMGatewaySettings()
            with patch.object(Client, "post", return_value=mock_response):
                auth = LLMGatewayS2SAuth(settings=settings)
                assert auth.access_token == "s2s-token-value"

    def test_s2s_token_client_error_returns_none(self, llmgw_s2s_env_vars):
        from uipath.llm_client.settings.llmgateway.auth import LLMGatewayS2SAuth

        mock_response = MagicMock()
        mock_response.is_error = True
        mock_response.status_code = 401
        mock_response.reason_phrase = "Unauthorized"

        with patch.dict(os.environ, llmgw_s2s_env_vars, clear=True):
            settings = LLMGatewaySettings()
            with patch.object(Client, "post", return_value=mock_response):
                auth = LLMGatewayS2SAuth(settings=settings)
                assert auth.access_token is None

    def test_s2s_token_server_error_returns_none(self, llmgw_s2s_env_vars):
        from uipath.llm_client.settings.llmgateway.auth import LLMGatewayS2SAuth

        mock_response = MagicMock()
        mock_response.is_error = True
        mock_response.status_code = 500
        mock_response.reason_phrase = "Server Error"

        with patch.dict(os.environ, llmgw_s2s_env_vars, clear=True):
            settings = LLMGatewaySettings()
            with patch.object(Client, "post", return_value=mock_response):
                auth = LLMGatewayS2SAuth(settings=settings)
                assert auth.access_token is None

    def test_s2s_missing_credentials_returns_none(self, llmgw_env_vars):
        from uipath.llm_client.settings.llmgateway.auth import LLMGatewayS2SAuth

        auth = LLMGatewayS2SAuth.__new__(LLMGatewayS2SAuth)
        auth.client_id = None
        auth.client_secret = None
        auth.base_url = "https://cloud.uipath.com"
        assert auth.get_llmgw_token() is None


class TestLLMGatewayBYOMValidation:
    """Tests for LLMGatewayBaseSettings.validate_byo_model."""

    def test_valid_operation_code(self, llmgw_env_vars):
        with patch.dict(os.environ, llmgw_env_vars, clear=True):
            settings = LLMGatewaySettings()
            settings.operation_code = "code1"
            model_info = {
                "modelName": "custom-model",
                "byomDetails": {"availableOperationCodes": ["code1", "code2"]},
            }
            settings.validate_byo_model(model_info)  # Should not raise

    def test_invalid_operation_code_raises(self, llmgw_env_vars):
        with patch.dict(os.environ, llmgw_env_vars, clear=True):
            settings = LLMGatewaySettings()
            settings.operation_code = "invalid-code"
            model_info = {
                "modelName": "custom-model",
                "byomDetails": {"availableOperationCodes": ["code1", "code2"]},
            }
            with pytest.raises(ValueError, match="operation code"):
                settings.validate_byo_model(model_info)

    def test_auto_picks_first_operation_code(self, llmgw_env_vars):
        with patch.dict(os.environ, llmgw_env_vars, clear=True):
            settings = LLMGatewaySettings()
            settings.operation_code = None
            model_info = {
                "modelName": "custom-model",
                "byomDetails": {"availableOperationCodes": ["auto-code"]},
            }
            settings.validate_byo_model(model_info)
            assert settings.operation_code == "auto-code"

    def test_auto_picks_first_with_warning_for_multiple(self, llmgw_env_vars):
        with patch.dict(os.environ, llmgw_env_vars, clear=True):
            settings = LLMGatewaySettings()
            settings.operation_code = None
            model_info = {
                "modelName": "custom-model",
                "byomDetails": {"availableOperationCodes": ["code1", "code2"]},
            }
            with patch("uipath.llm_client.settings.llmgateway.settings.logging") as mock_logging:
                settings.validate_byo_model(model_info)
                mock_logging.warning.assert_called_once()
            assert settings.operation_code == "code1"

    def test_no_operation_codes_no_change(self, llmgw_env_vars):
        with patch.dict(os.environ, llmgw_env_vars, clear=True):
            settings = LLMGatewaySettings()
            settings.operation_code = None
            model_info = {
                "modelName": "custom-model",
                "byomDetails": {"availableOperationCodes": []},
            }
            settings.validate_byo_model(model_info)
            assert settings.operation_code is None

    def test_no_byom_details(self, llmgw_env_vars):
        with patch.dict(os.environ, llmgw_env_vars, clear=True):
            settings = LLMGatewaySettings()
            settings.operation_code = None
            model_info = {"modelName": "custom-model"}
            settings.validate_byo_model(model_info)
            assert settings.operation_code is None


class TestLLMGatewayEndpoints:
    """Tests for LLMGatewayEndpoints enum."""

    def test_endpoint_values(self):
        from uipath.llm_client.settings.llmgateway.utils import LLMGatewayEndpoints

        assert LLMGatewayEndpoints.IDENTITY_ENDPOINT == "identity_/connect/token"
        assert LLMGatewayEndpoints.DISCOVERY_ENDPOINT == "llmgateway_/api/discovery"

    def test_normalized_endpoint_formatting(self):
        from uipath.llm_client.settings.llmgateway.utils import LLMGatewayEndpoints

        result = LLMGatewayEndpoints.NORMALIZED_ENDPOINT.value.format(api_type="chat/completions")
        assert result == "llmgateway_/api/chat/completions"

    def test_passthrough_endpoint_formatting(self):
        from uipath.llm_client.settings.llmgateway.utils import LLMGatewayEndpoints

        result = LLMGatewayEndpoints.PASSTHROUGH_ENDPOINT.value.format(
            vendor="openai", model="gpt-4o", api_type="completions"
        )
        assert result == "llmgateway_/api/raw/vendor/openai/model/gpt-4o/completions"


class TestLLMGatewayURLEdgeCases:
    """Tests for LLMGatewaySettings URL and header edge cases."""

    def test_build_base_url_raises_without_api_config(self, llmgw_env_vars):
        with patch.dict(os.environ, llmgw_env_vars, clear=True):
            settings = LLMGatewaySettings()
            with pytest.raises(ValueError, match="api_config is required"):
                settings.build_base_url(model_name="gpt-4o", api_config=None)

    def test_build_auth_headers_with_operation_code(self, llmgw_env_vars):
        env = {**llmgw_env_vars, "LLMGW_OPERATION_CODE": "test-op-code"}
        with patch.dict(os.environ, env, clear=True):
            settings = LLMGatewaySettings()
            headers = settings.build_auth_headers()
            assert headers["X-UiPath-LlmGateway-OperationCode"] == "test-op-code"

    def test_build_auth_headers_with_additional_headers(self, llmgw_env_vars):
        with patch.dict(os.environ, llmgw_env_vars, clear=True):
            settings = LLMGatewaySettings()
            settings.additional_headers = {"X-Custom": "value"}
            headers = settings.build_auth_headers()
            assert headers["X-Custom"] == "value"

    def test_build_auth_headers_includes_internal_ids(self, llmgw_env_vars):
        with patch.dict(os.environ, llmgw_env_vars, clear=True):
            settings = LLMGatewaySettings()
            headers = settings.build_auth_headers()
            assert headers["X-UiPath-Internal-AccountId"] == "test-org-id"
            assert headers["X-UiPath-Internal-TenantId"] == "test-tenant-id"


class TestLLMGatewaySingletonCacheKey:
    """Tests for LLMGatewayS2SAuth._singleton_cache_key including base_url."""

    def test_different_base_urls_produce_different_cache_keys(self, llmgw_env_vars):
        """Different base_urls with same credentials produce different cache keys."""
        from uipath.llm_client.settings.llmgateway.auth import LLMGatewayS2SAuth

        env1 = {**llmgw_env_vars, "LLMGW_URL": "https://alpha.uipath.com"}
        env2 = {**llmgw_env_vars, "LLMGW_URL": "https://beta.uipath.com"}

        with patch.dict(os.environ, env1, clear=True):
            settings1 = LLMGatewaySettings()
        with patch.dict(os.environ, env2, clear=True):
            settings2 = LLMGatewaySettings()

        key1 = LLMGatewayS2SAuth._singleton_cache_key(settings1)
        key2 = LLMGatewayS2SAuth._singleton_cache_key(settings2)
        assert key1 != key2

    def test_same_base_url_and_credentials_produce_same_cache_key(self, llmgw_env_vars):
        """Same base_url and credentials produce identical cache keys."""
        from uipath.llm_client.settings.llmgateway.auth import LLMGatewayS2SAuth

        with patch.dict(os.environ, llmgw_env_vars, clear=True):
            settings1 = LLMGatewaySettings()
        with patch.dict(os.environ, llmgw_env_vars, clear=True):
            settings2 = LLMGatewaySettings()

        key1 = LLMGatewayS2SAuth._singleton_cache_key(settings1)
        key2 = LLMGatewayS2SAuth._singleton_cache_key(settings2)
        assert key1 == key2

    def test_cache_key_includes_base_url(self, llmgw_env_vars):
        """The cache key tuple contains the base_url as its first element."""
        from uipath.llm_client.settings.llmgateway.auth import LLMGatewayS2SAuth

        with patch.dict(os.environ, llmgw_env_vars, clear=True):
            settings = LLMGatewaySettings()

        key = LLMGatewayS2SAuth._singleton_cache_key(settings)
        assert key[0] == settings.base_url


class TestDiscoveryCache:
    """Tests for get_available_models caching behavior."""

    @pytest.fixture(autouse=True)
    def _clear_discovery_cache(self):
        UiPathBaseSettings._discovery_cache.clear()

    def test_second_call_returns_cached_result(self, llmgw_env_vars):
        """Second call should not hit the network."""
        with patch.dict(os.environ, llmgw_env_vars, clear=True):
            settings = LLMGatewaySettings()

            mock_response = MagicMock()
            mock_response.is_error = False
            mock_response.json.return_value = [{"modelName": "gpt-4o", "vendor": "openai"}]

            with patch.object(Client, "get", return_value=mock_response) as mock_get:
                first = settings.get_available_models()
                second = settings.get_available_models()

                assert first == second
                mock_get.assert_called_once()

    def test_refresh_bypasses_cache(self, llmgw_env_vars):
        """refresh=True should fetch again even if cached."""
        with patch.dict(os.environ, llmgw_env_vars, clear=True):
            settings = LLMGatewaySettings()

            mock_response = MagicMock()
            mock_response.is_error = False
            mock_response.json.return_value = [{"modelName": "gpt-4o", "vendor": "openai"}]

            with patch.object(Client, "get", return_value=mock_response) as mock_get:
                settings.get_available_models()
                settings.get_available_models(refresh=True)

                assert mock_get.call_count == 2

    def test_different_settings_have_separate_caches(self, llmgw_env_vars):
        """Different cache keys should not share cached results."""
        env1 = {**llmgw_env_vars, "LLMGW_REQUESTING_PRODUCT": "product-a"}
        env2 = {**llmgw_env_vars, "LLMGW_REQUESTING_PRODUCT": "product-b"}

        mock_response = MagicMock()
        mock_response.is_error = False
        mock_response.json.return_value = [{"modelName": "gpt-4o", "vendor": "openai"}]

        with patch.object(Client, "get", return_value=mock_response) as mock_get:
            with patch.dict(os.environ, env1, clear=True):
                settings1 = LLMGatewaySettings()
                settings1.get_available_models()

            with patch.dict(os.environ, env2, clear=True):
                settings2 = LLMGatewaySettings()
                settings2.get_available_models()

            assert mock_get.call_count == 2

    def test_expired_entry_is_refetched(self, llmgw_env_vars):
        """An entry older than the TTL is fetched again, so catalog changes reach the process."""
        with patch.dict(os.environ, llmgw_env_vars, clear=True):
            settings = LLMGatewaySettings()

        old = [{"modelName": "gpt-4o", "vendor": "openai"}]
        new = [
            {"modelName": "gpt-4o", "vendor": "openai"},
            {"modelName": "gpt-5", "vendor": "openai"},
        ]
        with patch.object(
            Client, "get", side_effect=[_discovery_response(old), _discovery_response(new)]
        ) as mock_get:
            with patch("uipath.llm_client.settings.base.time.monotonic", return_value=1000.0):
                assert settings.get_available_models() == old
            ttl = UiPathBaseSettings._discovery_cache_ttl_seconds
            with patch(
                "uipath.llm_client.settings.base.time.monotonic", return_value=1000.0 + ttl - 1
            ):
                assert settings.get_available_models() == old
            with patch("uipath.llm_client.settings.base.time.monotonic", return_value=1000.0 + ttl):
                assert settings.get_available_models() == new
            assert mock_get.call_count == 2

    def test_seeded_entry_ignores_a_stale_timestamp(self, llmgw_env_vars):
        """A list put in the cache directly is not expired by an earlier fetch's timestamp."""
        with patch.dict(os.environ, llmgw_env_vars, clear=True):
            settings = LLMGatewaySettings()

        with patch.object(Client, "get", return_value=_discovery_response([])):
            with patch("uipath.llm_client.settings.base.time.monotonic", return_value=0.0):
                settings.get_available_models()
        seeded = [{"modelName": "seeded", "vendor": "openai"}]
        UiPathBaseSettings._discovery_cache[settings._discovery_cache_key()] = seeded

        with patch.object(Client, "get") as mock_get:
            assert settings.get_available_models() is seeded
            mock_get.assert_not_called()

    def test_cache_key_includes_requesting_product(self, llmgw_env_vars):
        """LLMGateway cache key should include requesting_product."""
        with patch.dict(os.environ, llmgw_env_vars, clear=True):
            settings = LLMGatewaySettings()
            key = settings._discovery_cache_key()
            assert settings.requesting_product in key


class TestGetModelInfo:
    """Tests for UiPathBaseSettings.get_model_info."""

    @pytest.fixture(autouse=True)
    def _clear_discovery_cache(self):
        UiPathBaseSettings._discovery_cache.clear()

    _MODELS = [
        {"modelName": "gpt-4o", "vendor": "OpenAi", "modelSubscriptionType": "UiPathOwned"},
        {
            "modelName": "gpt-4o",
            "vendor": "OpenAi",
            "modelSubscriptionType": "BYO",
            "byomDetails": {
                "integrationServiceConnectionId": "conn-123",
                "availableOperationCodes": ["op1"],
            },
        },
        {
            "modelName": "claude-3-opus",
            "vendor": "Anthropic",
            "modelSubscriptionType": "UiPathOwned",
        },
        {
            "modelName": "gemini-2.0-flash",
            "vendor": "VertexAi",
            "modelSubscriptionType": "UiPathOwned",
        },
    ]

    def _make_settings(self, llmgw_env_vars, models=None):
        with patch.dict(os.environ, llmgw_env_vars, clear=True):
            settings = LLMGatewaySettings()
        mock_response = MagicMock()
        mock_response.is_error = False
        mock_response.json.return_value = models if models is not None else self._MODELS
        # Pre-populate the cache so we don't need to mock Client.get on every call
        with patch.object(Client, "get", return_value=mock_response):
            settings.get_available_models()
        return settings

    def test_refetches_once_on_miss_and_finds_restored_model(self, llmgw_env_vars):
        """A process that cached a list without model X finds X once discovery returns it."""
        reduced = [m for m in self._MODELS if m["modelName"] != "claude-3-opus"]
        settings = self._make_settings(llmgw_env_vars, models=reduced)

        with patch.object(
            Client, "get", return_value=_discovery_response(self._MODELS)
        ) as mock_get:
            info = settings.get_model_info("claude-3-opus")
            assert info["modelName"] == "claude-3-opus"
            mock_get.assert_called_once()

            # The refreshed list is cached: the next lookup does not fetch again.
            assert settings.get_model_info("claude-3-opus")["modelName"] == "claude-3-opus"
            mock_get.assert_called_once()

    def test_hit_does_not_refetch(self, llmgw_env_vars):
        settings = self._make_settings(llmgw_env_vars)
        with patch.object(Client, "get") as mock_get:
            settings.get_model_info("claude-3-opus")
            mock_get.assert_not_called()

    def test_cold_cache_miss_fetches_only_once(self, llmgw_env_vars):
        """A list fetched by this very lookup is not fetched again on a miss."""
        with patch.dict(os.environ, llmgw_env_vars, clear=True):
            settings = LLMGatewaySettings()
        with patch.object(
            Client, "get", return_value=_discovery_response(self._MODELS)
        ) as mock_get:
            with pytest.raises(ModelNotFoundError, match="not found"):
                settings.get_model_info("nonexistent-model")
            mock_get.assert_called_once()

    def test_miss_after_refetch_raises(self, llmgw_env_vars):
        settings = self._make_settings(llmgw_env_vars)
        with patch.object(
            Client, "get", return_value=_discovery_response(self._MODELS)
        ) as mock_get:
            with pytest.raises(ModelNotFoundError, match="Model nonexistent-model not found"):
                settings.get_model_info("nonexistent-model")
            mock_get.assert_called_once()

    def test_failed_refetch_raises_model_not_found(self, llmgw_env_vars):
        """A discovery failure during the refetch keeps the ModelNotFoundError contract."""
        settings = self._make_settings(llmgw_env_vars)
        cached = UiPathBaseSettings._discovery_cache[settings._discovery_cache_key()]
        with patch.object(Client, "get", side_effect=RuntimeError("discovery down")):
            with pytest.raises(ModelNotFoundError, match="refreshing it failed") as exc_info:
                settings.get_model_info("nonexistent-model")
        assert isinstance(exc_info.value.__cause__, RuntimeError)
        # The cached list is kept when the refetch fails.
        assert UiPathBaseSettings._discovery_cache[settings._discovery_cache_key()] is cached

    def test_finds_model_by_name(self, llmgw_env_vars):
        settings = self._make_settings(llmgw_env_vars)
        info = settings.get_model_info("claude-3-opus")
        assert info["modelName"] == "claude-3-opus"

    def test_case_insensitive_lookup(self, llmgw_env_vars):
        settings = self._make_settings(llmgw_env_vars)
        info = settings.get_model_info("Claude-3-Opus")
        assert info["modelName"] == "claude-3-opus"

    def test_raises_on_unknown_model(self, llmgw_env_vars):
        settings = self._make_settings(llmgw_env_vars)
        with patch.object(Client, "get", return_value=_discovery_response(self._MODELS)):
            with pytest.raises(ValueError, match="not found"):
                settings.get_model_info("nonexistent-model")

    def test_filters_by_vendor_type(self, llmgw_env_vars):
        models = [
            {
                "modelName": "shared-name",
                "vendor": "OpenAi",
                "modelSubscriptionType": "UiPathOwned",
            },
            {
                "modelName": "shared-name",
                "vendor": "Anthropic",
                "modelSubscriptionType": "UiPathOwned",
            },
        ]
        settings = self._make_settings(llmgw_env_vars, models=models)
        info = settings.get_model_info("shared-name", vendor_type="anthropic")
        assert info["vendor"] == "Anthropic"

    def test_filters_by_byo_connection_id(self, llmgw_env_vars):
        settings = self._make_settings(llmgw_env_vars)
        info = settings.get_model_info("gpt-4o", byo_connection_id="conn-123")
        assert info["modelSubscriptionType"] == "BYO"

    def test_prefers_uipath_owned_when_no_byo_id(self, llmgw_env_vars):
        """When multiple matches exist and no byo_connection_id, prefer UiPathOwned."""
        settings = self._make_settings(llmgw_env_vars)
        info = settings.get_model_info("gpt-4o")
        assert info["modelSubscriptionType"] == "UiPathOwned"

    def test_calls_validate_byo_model_for_non_uipath_owned(self, llmgw_env_vars):
        """get_model_info should call validate_byo_model for BYO models."""
        settings = self._make_settings(llmgw_env_vars)
        with patch.object(settings, "validate_byo_model") as mock_validate:
            settings.get_model_info("gpt-4o", byo_connection_id="conn-123")
            mock_validate.assert_called_once()

    def test_skips_validate_byo_model_for_uipath_owned(self, llmgw_env_vars):
        """get_model_info should not call validate_byo_model for UiPath-owned models."""
        settings = self._make_settings(llmgw_env_vars)
        with patch.object(settings, "validate_byo_model") as mock_validate:
            settings.get_model_info("claude-3-opus")
            mock_validate.assert_not_called()

    def test_remaps_byo_connection_id_from_resource_overwrite(
        self, llmgw_env_vars, activate_connection_overwrite
    ):
        """A design-time connection id resolves to the one bound in the target folder."""
        activate_connection_overwrite("design-time-conn", "conn-123")
        settings = self._make_settings(llmgw_env_vars)

        info = settings.get_model_info("gpt-4o", byo_connection_id="design-time-conn")

        assert info["byomDetails"]["integrationServiceConnectionId"] == "conn-123"

    def test_keeps_byo_connection_id_when_no_overwrite_matches(
        self, llmgw_env_vars, activate_connection_overwrite
    ):
        activate_connection_overwrite("other-conn", "conn-123")
        settings = self._make_settings(llmgw_env_vars)

        with patch.object(Client, "get", return_value=_discovery_response(self._MODELS)):
            with pytest.raises(ValueError, match="not found"):
                settings.get_model_info("gpt-4o", byo_connection_id="design-time-conn")

    def test_ignores_overwrites_for_uipath_owned_models(
        self, llmgw_env_vars, activate_connection_overwrite
    ):
        activate_connection_overwrite("design-time-conn", "conn-123")
        settings = self._make_settings(llmgw_env_vars)

        info = settings.get_model_info("gpt-4o")

        assert info["modelSubscriptionType"] == "UiPathOwned"
