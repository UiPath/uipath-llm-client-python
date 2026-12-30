# UiPath LLM Client Changelog

All notable changes to `uipath_llm_client` (core package) will be documented in this file.

## [1.24.5] - 2026-12-30

### Security
- Bumped the `litellm` extra from 1.83.7 to 1.114.1. 1.83.7 is affected by 11 published advisories, including CVE-2026-49468 (critical), CVE-2026-59822, CVE-2026-47101, CVE-2026-47102, CVE-2026-40217 and CVE-2026-145673 (high); 1.114.1 by none.

## [1.24.3] - 2026-12-17

### Fixed
- Platform clients built from a job's environment send the job's current access token on each request, from `uipath.platform.common.get_host_access_token` (`get_host_access_token_async` in async clients), which `uipath-platform` 0.3.48 adds. From `uipath` 2.16.9, `UIPATH_ACCESS_TOKEN` keeps the job's starting token, so the 401 rotation from 1.23.4 alone finds nothing newer. When the job's host fails, a request goes out with the last token it gave. On a 401 the client asks once more and retries with a different token. With an older `uipath-platform`, clients behave as before. In a job without a host, they send their own token, as before.
- Settings built in a job accept an expired `UIPATH_ACCESS_TOKEN` when `uipath-platform` can report the job's current token, so a model built after the starting token expired no longer fails with "Access token is expired".

## [1.24.2] - 2026-12-15

### Fixed
- `UiPathAPIError.__str__` includes the gateway `Message` when the response body is a JSON object and that field is a non-empty string. A 403 whose reason phrase is only `Forbidden` now shows the gateway text, such as the model not being available as a UiPath-hosted model. Every other body field stays out of `str()`, including provider `error.message` text, because tracebacks print `str()` and that text can carry sensitive content. `body` and `__repr__` are unchanged.

## [1.24.1] - 2026-12-09

### Fixed
- `UiPathHttpxClient` and `UiPathHttpxAsyncClient` honor `HTTP_PROXY`, `HTTPS_PROXY`, `ALL_PROXY` and `NO_PROXY` when `trust_env=True` and no `transport` is given, the same way a plain httpx client does. Like plain httpx, when no proxy environment variable is set the clients also use the operating system proxy settings that `urllib.request.getproxies()` reads (Windows registry, macOS System Configuration); `trust_env=False` turns proxy lookup off. The OS proxy bypass list (Windows `ProxyOverride`, macOS proxy exceptions) is not applied, so hosts it excludes also go through the OS proxy. Any proxy environment variable, `NO_PROXY` alone included, replaces the OS settings entirely, so to reach those hosts directly set `HTTPS_PROXY`/`HTTP_PROXY` together with `NO_PROXY`, or pass `trust_env=False`. The retry transport was passed to httpx as `transport=`, and httpx reads the proxy environment variables only when it builds the default transport itself. The clients now build the retry transport for the default route and for each proxy route (environment or `proxy=`), so retries, SSL, limits and HTTP/2 settings apply on every route. `trust_env=False`, a caller `transport` and caller `mounts` behave as before.
- The retry transports close each error response they discard before the next attempt, so a retry no longer holds a connection-pool slot. The final error response stays open and readable.
- Requests with a streamed body (generator, iterator, file-like `content`, multipart upload) are sent once and are not retried, because a replay can fail or send different content. Requests with no body, bytes, str, JSON or form data, or with a body already read into memory, are still retried.

## [1.24.0] - 2026-12-09

### Added
- `encode_model_name` setting (`UIPATH_LLM_ENCODE_MODEL_NAME`), off by default. When on, the model is sent as one URL-encoded path segment in every endpoint that carries it in the path: the raw vendor completions and decisions routes and the embeddings route on the Platform backend, and the raw vendor route on the LLM Gateway backend. A model name containing `/`, such as `qwen/qwen3.8-27b`, is sent as `qwen%2Fqwen3.8-27b` and reaches the right route, where without it the `/` splits the name into two path segments and the call fails with 404. Only the characters a path segment cannot hold are encoded (`/`, `?`, `#`, `[`, `]`, `%`, spaces and non-ASCII), so Bedrock IDs such as `anthropic.claude-sonnet-4-5-20250929-v1:0`, Vertex IDs such as `claude-sonnet-4-5@20250929` and every other name produce the same URL either way.

## [1.23.4] - 2026-12-08

### Fixed
- When a request returns 401, Platform clients configured from the job environment check `UIPATH_ACCESS_TOKEN` for a replacement. If it changed, the client caches the replacement and retries once.

## [1.23.3] - 2026-11-25

### Changed
- The default retry waits as long as a Retry-After header asks, up to 600 seconds instead of 120 (`_DEFAULT_MAX_DELAY`). LLM Gateway rate-limit 429s can ask for up to 600 seconds, and retrying earlier gets another 429 and uses up an attempt. The exponential backoff without Retry-After is unchanged with the default 5 attempts (5/10/20/40 seconds).

## [1.23.2] - 2026-11-23

### Fixed
- The discovery cache expires: a model list cached by `get_available_models` is fetched again after 10 minutes (`_discovery_cache_ttl_seconds`, matching AgentHub's discovery cache), instead of living for the whole process.
- `get_model_info` fetches the model list once more before raising `ModelNotFoundError` when the cached list has no match. A long-lived process that cached a reduced list (for example a serverless execution instance running several jobs) finds a restored model on its next lookup instead of failing until it restarts. A failure of that refetch is raised as `ModelNotFoundError`, chained to the discovery error, and keeps the cached list.

## [1.23.1] - 2026-11-11

### Changed
- Declared the MIT license in the package metadata (`license = "MIT"`) and included the `LICENSE` file in the wheel. The `LICENSE` file itself is now MIT.

## [1.23.0] - 2026-11-10

### Added
- `PlatformSettings` sends the LLM Gateway sticky-session headers, `X-UiPath-LlmGateway-StickySession: true` and `X-UiPath-LlmGateway-StickySession-TransactionId`, when the run has an id. The transaction id is the conversation id of a conversational run (`UiPathConfig.conversation_id`), otherwise the job key (`UIPATH_JOB_KEY`). With it, the gateway serves every request of the run from the same model deployment, which a reasoning model needs when a request replays reasoning from an earlier response. A run with neither id sends no sticky-session headers.

### Changed
- Raised the `uipath-platform` floor to `>=0.3.4`, which adds `UiPathConfig.conversation_id`.

## [1.22.3] - 2026-11-05

### Added
- `VendorType.UIPATHMLS` (`"uipathmls"`) for UiPath-hosted models that discovery lists with vendor `UiPathMls`, such as `path-mini`.
- `UiPathLiteLLM` maps `uipathmls` to LiteLLM's `openai` provider. Discovery returns no `apiFlavor` for these models, so before this `UiPathLiteLLM(model_name="path-mini")` passed `uipathmls` to LiteLLM as the provider and failed with `LiteLLMUnknownProvider`. The gateway rejects streaming requests for this vendor, so `stream=True` fails with a 400.

## [1.22.0] - 2026-10-15

### Added
- `ApiType.DECISIONS` and the LLM Gateway's raw vendor decisions route, `.../raw/vendor/{vendor}/model/{model}/decisions`, for typed classification decisions. The Platform backend builds it with `EndpointManager.get_vendor_decisions_endpoint()` (`uipath-platform>=0.2.38`); the LLM Gateway backend templates the API type as before.
- `uipath.llm_client.clients.decisions.UiPathDecisionsClient`, a sync/async client for OpenAI's Decisions API (`POST /v1/decisions`: typed `choice` / `score` / `predicate` questions about a text or text-and-images `input`, answered with probabilities), calling the decisions route for vendor `openai`, e.g. `gpt-6-luna`.

### Changed
- `UiPathJevClient` calls `.../raw/vendor/typesafe/model/{model}/decisions`, where the LLM Gateway moved Jev, without an API flavor. The `.../completions` route with the `systemone` flavor is deprecated. Requests and responses are unchanged.

## [1.21.2] - 2026-10-14

### Fixed
- `PlatformSettings` asks AgentHub discovery for retired models too (`include_deprecated_models=True`, needs `uipath-platform>=0.2.37`). Once LLM Gateway scopes discovery by operation code, a model past its usage end date is listed only when asked for, flagged `isDeprecated` and described by its successor. Without it, `get_model_info` raised `ModelNotFoundError` for an agent still configured with the retired name, although the gateway serves that name on the successor.

## [1.21.1] - 2026-10-07

### Changed
- `UiPathJevClient` requires `model_name`, and `JEV_DEFAULT_MODEL` is removed. The previous default, `jev-latest`, is not served by the LLM Gateway (it serves only pinned versions, e.g. `jev-1.13.0`), so every call relying on it failed with 400 "Unsupported model used". A missing model is now an error at construction instead of a failed call.

## [1.21.0] - 2026-10-02

### Added
- `uipath.llm_client.clients.typesafe.UiPathJevClient`, a sync/async client for TypeSafe AI's Jev classification model (`systemone` API: typed `choice` / `score` / `noul` questions answered with probabilities). It calls the LLM Gateway's raw vendor passthrough (`.../raw/vendor/typesafe/model/{model}/completions`) with the configured client settings, reusing the UiPath httpx clients (retries incl. 429/529, logging, `UiPathAPIError` mapping).

## [1.20.1] - 2026-10-01

### Fixed
- `UiPathHttpxClient` / `UiPathHttpxAsyncClient` now pass `verify`, `cert`, `trust_env`, `http1`, `http2` and `limits` to the retryable transport they build by default. httpx ignores these client arguments when a transport is supplied, so the default transport verified TLS with httpx's own default (`SSL_CERT_FILE` / `SSL_CERT_DIR` if set, otherwise certifi) instead of the OS trust store, and ignored both an explicit `verify` and `UIPATH_DISABLE_SSL_VERIFY`. Hosts whose certificate chains to a private CA failed every LLM call with `CERTIFICATE_VERIFY_FAILED`, even with the CA in the OS store. A caller-supplied `transport` is still used as given.

## [1.20.0] - 2026-09-10

### Added
- `LLMGatewaySettings` honours `UIPATH_SERVICE_URL_LLMGATEWAY`, the per-service local override the Platform backend already uses. Request and discovery URLs go to that host as `/api/...`, without the `{org}/{tenant}/llmgateway_` prefix the cloud front door adds; the S2S token is still minted at `LLMGW_URL`. Unset, URLs are unchanged.

## [1.19.0] - 2026-09-09

### Added
- `UiPathHttpxClient` / `UiPathHttpxAsyncClient` now capture the per-request dollar cost the LLM Gateway reports for opted-in calls instead of dropping it. When a request carries `X-UiPath-LlmGateway-IncludeAssociatedDollarCost: true` (Passthrough API only), the value is exposed via `uipath.llm_client.utils.dollar_cost.get_captured_dollar_cost()` for the duration of the calling context. Non-streaming JSON responses are read from the top-level `associated_dollar_cost` field. Streaming responses are wrapped so the trailing frame the gateway appends after the vendor's terminal event — an SSE `data: {"associated_dollar_cost": ...}` event, or a `costMetadata` message on AWS event streams (Bedrock) — is picked up once the consumer finishes reading (including when the vendor SDK stops at `data: [DONE]` and closes the response without reading further). `None` means "not priced" and must never be read as $0; when a cost was requested but could not be read (compressed stream, lost event-stream framing, non-numeric value) a warning is logged so the gap is visible. Known residual: the gateway's SSE frame also reaches google-genai as a candidate-less chunk, so opted-in Gemini streams log langchain-google-genai's "Gemini produced an empty response" warning; the cost is still captured.

## [1.18.5] - 2026-09-07

### Fixed
- `UiPathAPIError.__str__` no longer includes the response body. The `traceback` module renders the final exception line with `str()`, so a relayed provider error body was copied verbatim into every printed stacktrace — including the one shipped as `AgentRun.Failed.ErrorTraceback` — regardless of what the consuming runtime chose to put in its own customer-facing error. The body is content of unknown sensitivity and may carry PII, so it now stays on the `body` attribute (unchanged, for callers that classify on it) and out of the serialized form. `__repr__` is unchanged.

## [1.18.0] - 2026-08-13

### Changed
- `PlatformBaseSettings.agenthub_config` now defaults to `codedagentsplayground` for design-time runs (local, Studio Web, or a debug session) instead of `None`, so coded-agent LLM calls draw the `CodedAgents.Playground` licensing pool. A deployed run — a real Orchestrator job that is neither a Studio Web project nor rooted to a debug session — still resolves to `None` (→ `AgentHub.LLM`). Callers that pass an explicit `agenthub_config` (low-code agents, evaluators via `get_chat_model(agenthub_config=...)`) override this default via `model_copy` and are unaffected; an explicit empty string is left as an opt-out. Setting `UIPATH_AGENTHUB_CONFIG` still wins over the computed default.
- The design-time-vs-deployed decision uses the shared `resolve_coded_agenthub_config` helper from `uipath.platform` (bumped floor to `uipath-platform>=0.2.19`) so all coded frameworks (langchain / llamaindex / openai-agents) classify runs identically.

## [1.17.2] - 2026-08-13

### Fixed
- Resource binding overwrites are now applied to `byo_connection_id`, in both the `get_model_info` discovery lookup and the `X-UiPath-LlmGateway-ByoIsConnectionId` routing header.

## [1.17.1] - 2026-07-17

### Added
- `ModelNotFoundError` — raised by `UiPathBaseSettings.get_model_info` when a model name is absent from the discovery API response. It subclasses both `ValueError` (so existing `except ValueError` handlers are unaffected) and `UiPathError` (so it is catchable across the UiPath LLM error taxonomy), and carries the new `UiPathLLMErrorCode.MODEL_NOT_FOUND` code. This lets callers distinguish a genuine discovery-miss from the other `ValueError`s the factory/settings code can raise (unsupported vendor, missing `agenthub_config`, invalid kwargs) instead of matching on message text.
- `UiPathLLMErrorCode.MODEL_NOT_FOUND` semantic error code.

## [1.17.0] - 2026-07-14

### Changed
- Restored retry parity with the legacy uipath-langchain-python chat-client retryers (`BedrockRetryer`) that the shared transports replaced. Under throttling that outlasted the previous budget, runs that the legacy client absorbed silently were now failing.
  - Default retry budget is now **5 attempts** (was 3) with exponential backoff starting at **5s** (was 2s) capped at **120s** (was 60s) — waits of ~5/10/20/40s, an absorption window of roughly 75s instead of ~6s.
  - **Retry-After / x-retry-after is honored on any error status**, not just 429: the header caps the wait for every `UiPathAPIError`, and its presence forces a retry even for otherwise non-retryable statuses (an explicit server retry request). `retry_after` moved from `UiPathRateLimitError` up to `UiPathAPIError`.
  - **HTTP 524** (Cloudflare origin timeout) is retryable again via the new `UiPathOriginTimeoutError`; 529 remains retryable.
  - **Connection-level failures are retried**: `httpx.TimeoutException` (connect/read/write/pool timeouts), `httpx.ConnectError`, and `httpx.RemoteProtocolError` — the union of what the legacy Bedrock (botocore timeout/connection errors) and Vertex (httpx timeouts, connect errors, remote-protocol errors) retryers handled.

### Added
- `UiPathOriginTimeoutError` (HTTP 524), exported from `uipath.llm_client`.

## [1.16.3] - 2026-07-13

### Fixed
- Request headers that differ only by casing are now merged before authentication in the shared synchronous and asynchronous HTTPX clients. This prevents provider SDKs from emitting duplicate fields such as `User-Agent` and `user-agent`, while preserving intentionally repeated values that use the winning spelling.

## [1.16.2] - 2026-07-06

### Added
- `UiPathLLMErrorCode` — a public string enum of stable semantic error codes independent of provider exception types or provider-specific message text. It currently includes `UNSUPPORTED_MIME_TYPE`.
- `UiPathError` now carries optional semantic context: `error_code` (a stable machine-readable identifier, preferably from `UiPathLLMErrorCode`) and `detail` (best-effort diagnostic detail from the mapped lower-level error).

### Changed
- `as_uipath_error` now resolves errors with HTTP status as authoritative: the cause chain is scanned for an `httpx.Response` first, so a real status always outranks a client-side classifier match elsewhere in the chain (which may be incidental `__context__` rather than the failure). Only when no response exists anywhere is the error offered to the `_CLIENT_SIDE_CLASSIFIERS` registry (extension point for future non-HTTP semantic codes, e.g. the unsupported-MIME case). Previously client-side classifiers ran first and could mask an authenticated/rate-limited/server error carrying an unrelated marker.

## [1.16.0] - 2026-07-03

### Added
- Per-service URL overrides for local development. `build_base_url` now consults `resolve_service_url(endpoint_path)` (from `uipath.platform.common`) before constructing the final URL. When a `UIPATH_SERVICE_URL_<SERVICE>` env var is set (e.g. `UIPATH_SERVICE_URL_AGENTHUB=http://localhost:8080`), requests are redirected to that local server with the org/tenant and service prefix stripped. Without an override, behaviour is unchanged — the URL is still `{base_url}/{endpoint_path}`.

## [1.15.1] - 2026-07-03

### Changed
- Bumped `uipath-platform` to `>=0.1.91` — 0.1.89/0.1.90 crashed with a circular-import `ImportError` when importing `IdentityService` (fixed upstream in UiPath/uipath-python#1787).

## [1.15.0] - 2026-06-25

### Added
- `UiPathError` — a common root exception for everything the client can raise, re-exported from `uipath.llm_client`. `UiPathAPIError` (and therefore every status-specific subclass) now inherits from it, so `except UiPathError` is a single catch-all across all backends and providers. Fully backward compatible: `UiPathAPIError` still inherits `httpx.HTTPStatusError` and all existing handlers keep working.
- `as_uipath_error(exc)` and the `wrap_provider_errors()` context manager (in `uipath.llm_client.utils.exceptions`). They convert a provider/SDK exception into the matching UiPath exception so callers handle one taxonomy regardless of which provider produced the error. The cause chain (`__cause__`/`__context__`) is walked for an `httpx.Response`; when found, its status code is mapped onto the corresponding `UiPathAPIError` subclass (a 429 → `UiPathRateLimitError`, a 400 → `UiPathBadRequestError`, …) so semantic handling is identical across providers — including providers (e.g. Google) that wrap the response-bearing error one level down. When no response is available anywhere in the chain (client-side validation errors, connection failures) the `UiPathError` root is returned. The original provider exception is preserved as `__cause__`.

### Changed
- `UiPathRateLimitError.retry_after` is now parsed lazily from `self.response` (via a property) instead of being cached in `__init__`. `_parse_retry_after` and the parsing behaviour are unchanged.
- `patch_raise_for_status` now routes the httpx `HTTPStatusError` through `wrap_provider_errors`, so direct `raise_for_status()` callers and provider SDK exceptions share a single conversion path. The raised `UiPathAPIError` now carries the original `HTTPStatusError` as `__cause__` (previously `None`); status mapping is unchanged.

### Note
- Provider errors are surfaced as **pure** UiPath types: an `openai.RateLimitError` raised through a passthrough chat model becomes a `UiPathRateLimitError` and is **not** catchable as `openai.RateLimitError` (the vendor exception is kept as `__cause__`). Standardise handlers on `UiPathError` and its subclasses.

## [1.14.0] - 2026-06-15

### Added
- `ApiFlavor.ANTHROPIC_MESSAGES` (`"AnthropicMessages"`) for Bedrock-hosted Claude models that the discovery endpoint exposes with the native Anthropic Messages wire format. The value is the discovery string verbatim because it is forwarded as the `X-UiPath-LlmGateway-ApiFlavor` header. Also mapped in `API_FLAVOR_TO_VENDOR_TYPE` to `VendorType.AWSBEDROCK` so it resolves to the Bedrock passthrough route when discovery omits the vendor field.

## [1.13.1] - 2026-06-09

### Fixed
- `PlatformSettings` now accepts non-JWT access tokens (e.g. opaque UiPath reference tokens) for `UIPATH_ACCESS_TOKEN`. Previously any token that was not a parseable JWT failed validation with "Invalid access token: expected JWT with at least 2 dot-separated parts". Token introspection is now best-effort: `is_token_expired` returns `False` when the token is not a parseable JWT, and the settings validator only extracts `client_id` when the token is a parseable JWT. Added `try_parse_access_token` helper in `uipath.llm_client.settings.platform.utils`.

## [1.13.0] - 2026-05-27

### Added
- `UiPathRequestTimeoutError` (HTTP 408) and `UiPathBadGatewayError` (HTTP 502) exception classes. Both are registered in `_STATUS_CODE_TO_EXCEPTION`, re-exported from `uipath.llm_client`, and inherit from `UiPathAPIError` for compatibility with existing handlers.

### Changed
- **Default retry set expanded.** `_DEFAULT_RETRY_ON_EXCEPTIONS` in `uipath.llm_client.utils.retry` now covers `UiPathRequestTimeoutError` (408), `UiPathRateLimitError` (429), `UiPathBadGatewayError` (502), `UiPathServiceUnavailableError` (503), `UiPathGatewayTimeoutError` (504), and `UiPathTooManyRequestsError` (529) — up from `{429, 529}`. Applies to every provider client (`UiPathOpenAI`, `UiPathAnthropic*`, `UiPathGoogle`) since they all share the same `UiPathHttpxClient`-backed retry transport. `Retry-After` / `x-retry-after` headers and exponential backoff with jitter behave as before.
- **`UiPathHttpxClient` / `UiPathHttpxAsyncClient` default `max_retries` raised from `0` to `3`.** Callers that pass `max_retries=None` (or omit it entirely) now get 3 retries by default. Pass `max_retries=0` explicitly to opt out — `max_retries=0` continues to disable retries, so the opt-out path is unchanged.

## [1.12.2] - 2026-05-24

### Changed
- Bumped the default Azure OpenAI API version from `2025-03-01-preview` to `2025-04-01-preview` in the OpenAI passthrough handler's `base_api_config`.

## [1.11.3] - 2026-05-21

### Added
- `uipath.llm_client.utils.sampling.strip_disabled_fields`: eagerly nulls instance attributes whose names appear in `disabled_params` and whose current values match `is_disabled_value`. Sibling of `strip_disabled_kwargs` for the case where vendor SDKs (langchain-anthropic, langchain-aws) read `self.<field>` rather than per-call `**kwargs` when building request bodies. Each strip logs a warning that includes the original value so callers can see exactly what was dropped.

## [1.11.2] - 2026-05-18

### Changed
- Increased the default `X-UiPath-LLMGateway-TimeoutSeconds` request header value in `UIPATH_DEFAULT_REQUEST_HEADERS` from `295` to `895` seconds.

## [1.11.0] - 2026-05-08

### Changed
- **Behavior change**: `PlatformSettings.agenthub_config` field default flipped from `"agentsruntime"` to `None`. When unset, the `X-UiPath-AgentHub-Config` header is omitted from outgoing requests. The `UIPATH_AGENTHUB_CONFIG` environment variable still wins when set.

## [1.10.0] - 2026-04-23

### Added
- `uipath.llm_client.utils.sampling` module exposing `DISABLED_SAMPLING_PARAMS`, `disabled_params_from_model_details`, `is_disabled_value`, and `strip_disabled_kwargs`. The helpers use the langchain-openai-style `disabled_params` format (`{name: None | [values]}`) so they compose with the existing `langchain_openai._filter_disabled_params` path. `disabled_params_from_model_details` derives the disabled-param map from a discovery-endpoint `modelDetails` dict (today: `shouldSkipTemperature=True` disables the full sampling set — temperature, top_p, top_k, frequency/presence penalty, seed, logit_bias, logprobs, top_logprobs).

## [1.9.9] - 2026-04-23

### Changed
- Bumped dependency floors to the latest installed versions: `uipath-platform>=0.1.35`.

## [1.9.8] - 2026-04-22

### Changed
- Added upper-bound version constraints (`<next_major`) to all production and dev dependencies to prevent unexpected breaking changes from major-version upgrades.
- `litellm` is now pinned to an exact version (`==1.83.7`) due to its frequent breaking changes between minor releases.

## [1.9.6] - 2026-04-22

### Changed
- Bumped `uipath-platform>=0.1.34` to match the latest installed version.

## [1.9.5] - 2026-04-21

### Added
- `utils.headers.UIPATH_DEFAULT_REQUEST_HEADERS` public constant — the single source of truth for built-in gateway request headers (`X-UiPath-LLMGateway-TimeoutSeconds=295`, `X-UiPath-LLMGateway-AllowFull4xxResponse=false`). `UiPathHttpxClient._default_headers` now references this constant; the langchain base client reuses the same constant for its `class_default_headers`.

## [1.9.4] - 2026-04-21

### Changed
- Bumped dependency floors to the latest released versions: `pydantic-settings>=2.14.0`, `uipath-platform>=0.1.32`, `google-genai>=1.73.1`, `anthropic>=0.96.0`, `litellm>=1.83.7`.

## [1.9.2] - 2026-04-17

### Changed
- `PlatformBaseSettings.build_auth_headers()` now uses the header-name constants from `uipath.platform.common.constants` (lowercase canonical form). HTTP header names are case-insensitive so wire-level behavior is unchanged.
- `UIPATH_PROCESS_KEY` is now URL-encoded (`urllib.parse.quote(..., safe="")`) before being placed in `X-UiPath-ProcessKey`, matching the platform-wide convention.

### Added
- `HEADER_LICENSING_CONTEXT` header populated dynamically from `UiPathConfig.licensing_context` when set.

## [1.9.1] - 2026-04-17

### Added
- `utils.model_family.is_anthropic_model_name()` helper and `ANTHROPIC_MODEL_NAME_KEYWORDS` tuple — name-based Claude detection for BYOM deployments where discovery does not expose `modelFamily`

### Fixed
- `UiPathLiteLLM` now detects Claude-family models by name when `modelFamily` is unavailable (BYOM), correctly routing Bedrock/Vertex provider selection and default flavors

## [1.9.0] - 2026-04-17

### Added
- `ModelFamily` StrEnum constants (`OPENAI`, `GOOGLE_GEMINI`, `ANTHROPIC_CLAUDE`) for model family matching
- `get_model_info()` on `UiPathBaseSettings` — centralized model lookup with filtering by name, vendor, and BYO connection ID
- Discovery cache on `get_available_models()` keyed by settings properties, with `refresh` parameter to bypass

### Changed
- `get_available_models()` is now a concrete cached method on the base class; subclasses implement `_fetch_available_models()` instead
- `validate_byo_model()` is now a default no-op on the base class (only LLMGateway overrides it) and is called automatically inside `get_model_info()`
- LiteLLM client uses `get_model_info()` instead of duplicating model discovery logic

## [1.8.3] - 2026-04-16

### Added
- BYOM API flavor constants for discovery endpoint: `OpenAiChatCompletions`, `OpenAiResponses`, `OpenAiEmbeddings`, `GeminiGenerateContent`, `GeminiEmbeddings`, `AwsBedrockInvoke`, `AwsBedrockConverse`
- `BYOM_TO_ROUTING_FLAVOR` mapping to resolve BYOM discovery flavors to routing-level API flavors
- Extended `API_FLAVOR_TO_VENDOR_TYPE` with BYOM flavor entries for automatic vendor resolution
- LiteLLM client now resolves BYOM discovery flavors to correct routing flavors and litellm providers

## [1.8.2] - 2026-04-13

### Fixed
- Removed top-level import of `UiPathLiteLLM` from `__init__.py` to avoid `ImportError` when the optional `litellm` dependency is not installed

## [1.8.0] - 2026-04-08

### Added
- `UiPathLiteLLM` — provider-agnostic LLM client powered by LiteLLM
  - `completion` / `acompletion` for chat completions across all providers
  - `embedding` / `aembedding` for embeddings
  - Automatic model discovery from the UiPath backend — detects vendor, api_flavor, and model family
  - Optional `vendor_type` and `api_flavor` overrides (same pattern as LangChain factory)
  - Supports OpenAI (chat-completions + responses API), Gemini, Bedrock (invoke + converse), and Vertex AI Claude
  - All HTTP routed through UiPath httpx transport (auth, retry, headers) — no direct calls to Google/AWS/OpenAI
  - Explicit completion parameters with full IDE autocomplete
- `litellm` as an optional dependency (`uv add uipath-llm-client[litellm]`)
- `_strict_response_validation` parameter to all Anthropic client classes

### Changed
- Updated dependency versions: `uipath-platform>=0.1.21`, `anthropic>=0.91.0`, `litellm>=1.83.4`

## [1.7.0] - 2026-04-03

### Added
- `UiPathNormalizedClient` — provider-agnostic LLM client with no optional dependencies
  - `client.completions.create/acreate/stream/astream` for chat completions
  - `client.embeddings.create/acreate` for embeddings
  - Structured output via `response_format` (Pydantic, TypedDict, dict, json_object)
  - Tool calling with dicts, Pydantic models, or callables
  - Streaming with SSE parsing
  - Full vendor parameter coverage: OpenAI (reasoning, logprobs, logit_bias), Anthropic (thinking, top_k), Google (thinking_level/budget, safety_settings, cached_content)
  - Typed response models: `ChatCompletion`, `ChatCompletionChunk`, `EmbeddingResponse`
  - Accepts both dict and Pydantic model messages

## [1.6.0] - 2026-04-03

### Fixed
- Set `api_flavor` to `None` for ANTHROPIC and AZURE vendor types
- Add ANTHROPIC/AZURE cases to validator and remove unused `original_message` parameter
- Fix VertexAI `default_headers` consistency and demo import path
- Fix LLMGateway singleton cache key to include `base_url`

## [1.5.10] - 2026-03-26

### Changed
- Removed `X-UiPath-LLMGateway-AllowFull4xxResponse` from default request headers to avoid PII leakage in logs

## [1.5.9] - 2026-03-26

### Fixed
- Use `availableOperationCodes` field (instead of `operationCodes`) when validating BYOM operation codes

## [1.5.8] - 2026-03-26

### Fixed
- Pass `base_url` to `OpenAI` and `AsyncOpenAI` constructors in `UiPathOpenAI` and `UiPathAsyncOpenAI` to ensure the correct endpoint is forwarded to the underlying SDK clients

## [1.5.7] - 2026-03-23

### Fixed
- Added mapping api_flavor to vendor_type

## [1.5.6] - 2026-03-21

### Feature
- Added `_DYNAMIC_REQUEST_HEADERS` ContextVar and helper functions (`get_dynamic_request_headers`, `set_dynamic_request_headers`) to `utils/headers.py`
- Inject dynamic request headers in httpx `send()` for both sync and async clients

## [1.5.5] - 2026-03-19

### Fixed
- Fix headers for Platform Settings

## [1.5.3] - 2026-03-18

### Fixed
- Factory function fix

## [1.5.2] - 2026-03-18

### Fixed
- Factory function fix

## [1.5.1] - 2026-03-17

### Fixed
- Added error message for normalized embeddings on UiPath Platform (AgentHub/Orchestrator) as there is no supported endpoint
- Fix endpoints for platform to remove api version

## [1.5.0] - 2026-03-16

### Stable Version 1.5.0
- added also backend for orchestrator and renamed AgentHubSettings to PlatformSetting (contains both agenthub and orchestrator)
- removed dependencies from 'uipath', now the repo depends on uipath.platform
- renamed var UIPATH_LLM_BACKEND with UIPATH_LLM_SERVICE in order to match uipath.platform
- More test fixes and documentation update

## [1.4.0] - 2026-03-13

### New client
- Added UiPathChatAnthropicBedrock

### Tests
- added sqlite serializer
- test updates
- new cassettes

### Fixed
- Added constants for VendorType and ApiFlavor

## [1.3.0] - 2026-03-10

### Version Bump
- Stable release
- Fixes

## [1.2.4] - 2026-02-26

### Refactor
- Restructured project such that uipath_llm_client can be included in uipath as submodule.
- imports are now from uipath.llm_client instead of uipath_llm_client

## [1.2.3] - 2026-02-25

### Feature
- Capture LLMGW headers

## [1.2.2] - 2026-02-23

### Fixed
- Fixes to discovery endpoint on LLMGW

## [1.2.1] - 2026-02-18

### Fixed
- Timeout fixes, change typing from int to float
- remove timeout=None from all clients -> caused overriding the default timeout set up on the UiPathHttpxClient

## [1.2.0] - 2026-02-18

### Stable release

### Fixed
- Fixed agenthub auth when token already exists

## [1.1.1] - 2026-02-12

### Fixed
- Small fixes on openai client

## [1.1.0] - 2026-02-11

### Stable release
- Added BYOM validation for settings
- Stable release

## [1.0.13] - 2026-02-05

### Fixed
- Fixed headers on llmgw settings

## [1.0.12] - 2026-02-05

### Fixed
- Added 295 as default llmgateway timeout to avoid problems on the backend side

## [1.0.11] - 2026-02-05

### Feature
- Added retry handler on 429 to include the retry-after header

## [1.0.10] - 2026-02-04

### Fixed
- Import TypedDict from typing_extension

### Fixed
- import @override from typing_extension

## [1.0.8] - 2026-02-04

### Fixed
- Fixed a typing issue of Singleton

## [1.0.7] - 2026-02-04

### Fixed
- Added py.typed to the package

## [1.0.6]

### Fixed
- Fixed model discovery on AgentHub Settings.

## [1.0.5] - 2026-02-03

### Refactor
- Updated documentation to include the new aliases for settings

## [1.0.4] - 2026-02-03

### Fixed
- Adjusted retry logic, now 0 means no retries, 1 means one retry

## [1.0.3] - 2026-02-02

### Refactor
- moved the logic of get_httpx_ssl_client_kwargs from the uipath package to this package; 

## [1.0.2] - 2026-02-02

### Fixed
- Fixed endpoints on AgentHub Settings

## [1.0.1] - 2026-01-30

### Fixed
- Map 400 Bad requests on S2S to 401 Unauthorized for better readability

## [1.0.0] - 2026-01-30

### Official Release
- First stable release of the UiPath LLM Client
- API considered stable; semantic versioning will be followed from this point forward

### Highlights
- Unified client architecture supporting both AgentHub and LLMGateway backends
- Production-ready passthrough clients for OpenAI, Google, Anthropic, AWS Bedrock, VertexAI, and Azure AI
- Normalized API for provider-agnostic LLM access
- Comprehensive authentication support (CLI-based for AgentHub, S2S for LLMGateway)
- Full async/sync support with streaming capabilities
- Robust error handling and retry logic

## [0.3.x] - 2026-01-29

### Release
- First public release accessible to test.pypi of the UiPath LLM Client
- Production-ready for both AgentHub and LLMGateway backends

### Documentation
- Complete rewrite of README.md with architecture overview, installation instructions, and comprehensive usage examples
- Added detailed documentation for `AgentHubSettings` and `LLMGatewaySettings` with all configuration options
- Added module-level docstrings to all major modules

### Features
- Added `get_default_client_settings()` factory function for easy backend selection
- Added `UIPATH_LLM_BACKEND` environment variable for runtime backend switching
- Improved error handling with `UiPathAPIError` hierarchy for specific HTTP status codes

## [0.2.x] - 2026-01-15

### Architecture
- Split monolithic package into two separate packages:
  - `uipath_llm_client` - Core HTTP client with authentication and retry logic
  - `uipath_langchain_client` - LangChain-specific integrations (moved to separate package)
- Merged LLMGateway and AgentHub client implementations into unified architecture
- Introduced `UiPathBaseSettings` as common base for backend-specific settings

### Features
- Added `AgentHubSettings` with automatic CLI-based authentication via `uipath auth`
- Added `LLMGatewaySettings` with S2S (server-to-server) authentication support
- Added support for BYO (Bring Your Own) model connections via `byo_connection_id`
- Unified retry logic with configurable `RetryConfig`

### Breaking Changes
- Package structure changed; imports need to be updated from `uipath_llmgw_client` to `uipath_llm_client`
- Settings classes renamed for consistency

## [0.1.x] - 2025-12-20

### Initial Development Release
- Core HTTP client with authentication and request handling
- Passthrough clients for completions and embeddings:
  - OpenAI/Azure OpenAI
  - Google Gemini
  - Anthropic
  - AWS Bedrock
  - Vertex AI
  - Azure AI
- Normalized API for provider-agnostic requests
- Streaming support (sync and async)
- Retry logic with exponential backoff
- Custom exception hierarchy for API errors
- Wrapped all clients to use httpx for consistent HTTP handling
