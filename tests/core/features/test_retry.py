"""Tests for retry logic."""

import logging
import socket
import struct
import threading
from collections.abc import Iterator
from unittest.mock import MagicMock, patch

import httpx
import pytest

from uipath.llm_client.httpx_client import UiPathHttpxAsyncClient, UiPathHttpxClient
from uipath.llm_client.utils.exceptions import (
    UiPathBadGatewayError,
    UiPathError,
    UiPathGatewayTimeoutError,
    UiPathInternalServerError,
    UiPathOriginTimeoutError,
    UiPathRateLimitError,
    UiPathRequestTimeoutError,
    UiPathServiceUnavailableError,
    UiPathTooManyRequestsError,
    wrap_provider_errors,
)
from uipath.llm_client.utils.retry import (
    _DEFAULT_RETRY_ON_EXCEPTIONS,
    RetryableAsyncHTTPTransport,
    RetryableHTTPTransport,
    RetryConfig,
)

_NO_DELAY_CONFIG: RetryConfig = {"initial_delay": 0, "max_delay": 0, "jitter": 0}


class TestDefaultRetryOnExceptions:
    """Pins the default retry set: HTTP 408/429/502/503/504/524/529 plus
    connection-level failures, matching the legacy uipath-langchain-python
    chat-client retryers."""

    def test_default_set_covers_required_status_codes(self):
        assert set(_DEFAULT_RETRY_ON_EXCEPTIONS) == {
            UiPathRequestTimeoutError,
            UiPathRateLimitError,
            UiPathBadGatewayError,
            UiPathServiceUnavailableError,
            UiPathGatewayTimeoutError,
            UiPathOriginTimeoutError,
            UiPathTooManyRequestsError,
            httpx.TimeoutException,
            httpx.ConnectError,
            httpx.RemoteProtocolError,
            httpx.ReadError,
        }

    def test_internal_server_error_is_not_retried_by_default(self):
        assert UiPathInternalServerError not in _DEFAULT_RETRY_ON_EXCEPTIONS


class TestRetryConfig:
    """Tests for RetryConfig TypedDict."""

    def test_retry_config_defaults(self):
        """Test RetryConfig can be created with defaults."""
        config: RetryConfig = {}
        assert config.get("initial_delay") is None  # Will use default
        assert config.get("max_delay") is None
        assert config.get("jitter") is None

    def test_retry_config_custom_values(self):
        """Test RetryConfig with custom values."""
        config: RetryConfig = {
            "initial_delay": 1.0,
            "max_delay": 30.0,
            "jitter": 0.5,
            "exp_base": 2.0,
            "retry_on_exceptions": (UiPathRateLimitError,),
        }
        assert config["initial_delay"] == 1.0
        assert config["max_delay"] == 30.0
        assert config["jitter"] == 0.5
        assert config["exp_base"] == 2.0


class TestRetryableHTTPTransport:
    """Tests for RetryableHTTPTransport."""

    def test_transport_inherits_from_http_transport(self):
        """Test transport inherits from HTTPTransport."""
        from httpx import HTTPTransport

        assert issubclass(RetryableHTTPTransport, HTTPTransport)

    def test_transport_no_retry_when_max_retries_0(self):
        """Test no retry logic when max_retries is 0."""
        transport = RetryableHTTPTransport(max_retries=0)
        assert transport.retryer is None

    def test_transport_has_retryer_when_max_retries_1(self):
        """Test retryer is created when max_retries is 1."""
        transport = RetryableHTTPTransport(max_retries=1)
        assert transport.retryer is not None

    def test_transport_has_retryer_when_max_retries_gt_1(self):
        """Test retryer is created when max_retries > 1."""
        transport = RetryableHTTPTransport(max_retries=3)
        assert transport.retryer is not None

    def test_transport_with_custom_retry_config(self):
        """Test transport with custom retry config."""
        config: RetryConfig = {
            "initial_delay": 0.1,
            "max_delay": 1.0,
            "jitter": 0.1,
        }
        transport = RetryableHTTPTransport(max_retries=3, retry_config=config)
        assert transport.retryer is not None


class TestRetryableAsyncHTTPTransport:
    """Tests for RetryableAsyncHTTPTransport."""

    def test_async_transport_inherits_from_async_http_transport(self):
        """Test async transport inherits from AsyncHTTPTransport."""
        from httpx import AsyncHTTPTransport

        assert issubclass(RetryableAsyncHTTPTransport, AsyncHTTPTransport)

    def test_async_transport_no_retry_when_max_retries_0(self):
        """Test no retry logic when max_retries is 0."""
        transport = RetryableAsyncHTTPTransport(max_retries=0)
        assert transport.retryer is None

    def test_async_transport_has_retryer_when_max_retries_1(self):
        """Test retryer is created when max_retries is 1."""
        transport = RetryableAsyncHTTPTransport(max_retries=1)
        assert transport.retryer is not None

    def test_async_transport_has_retryer_when_max_retries_gt_1(self):
        """Test retryer is created when max_retries > 1."""
        transport = RetryableAsyncHTTPTransport(max_retries=3)
        assert transport.retryer is not None


class TestWaitRetryAfterWithFallback:
    """Tests for wait_retry_after_with_fallback strategy."""

    def test_uses_retry_after_from_rate_limit_error(self):
        from uipath.llm_client.utils.retry import wait_retry_after_with_fallback

        strategy = wait_retry_after_with_fallback(initial=1, max=60, exp_base=2, jitter=0)

        # Create a mock retry state with a UiPathRateLimitError that has retry_after
        mock_outcome = MagicMock()
        mock_outcome.failed = True
        exc = MagicMock(spec=UiPathRateLimitError)
        exc.retry_after = 15.0
        mock_outcome.exception.return_value = exc

        retry_state = MagicMock()
        retry_state.outcome = mock_outcome

        wait_time = strategy(retry_state)
        assert wait_time == 15.0

    def test_caps_retry_after_at_max_delay(self):
        from uipath.llm_client.utils.retry import wait_retry_after_with_fallback

        strategy = wait_retry_after_with_fallback(initial=1, max=10, exp_base=2, jitter=0)

        mock_outcome = MagicMock()
        mock_outcome.failed = True
        exc = MagicMock(spec=UiPathRateLimitError)
        exc.retry_after = 120.0
        mock_outcome.exception.return_value = exc

        retry_state = MagicMock()
        retry_state.outcome = mock_outcome

        wait_time = strategy(retry_state)
        assert wait_time == 10.0  # Capped at max

    def test_uses_retry_after_from_any_api_error(self):
        """Retry-After is honored for any status error, not just 429 (legacy parity)."""
        from uipath.llm_client.utils.retry import wait_retry_after_with_fallback

        strategy = wait_retry_after_with_fallback(initial=1, max=60, exp_base=2, jitter=0)

        mock_outcome = MagicMock()
        mock_outcome.failed = True
        exc = MagicMock(spec=UiPathServiceUnavailableError)
        exc.retry_after = 7.0
        mock_outcome.exception.return_value = exc

        retry_state = MagicMock()
        retry_state.outcome = mock_outcome

        assert strategy(retry_state) == 7.0

    def test_fallback_to_exponential_backoff(self):
        from uipath.llm_client.utils.retry import wait_retry_after_with_fallback

        strategy = wait_retry_after_with_fallback(initial=1, max=60, exp_base=2, jitter=0)

        # Error without a Retry-After hint
        mock_outcome = MagicMock()
        mock_outcome.failed = True
        exc = MagicMock(spec=UiPathInternalServerError)
        exc.retry_after = None
        mock_outcome.exception.return_value = exc

        retry_state = MagicMock()
        retry_state.outcome = mock_outcome

        with patch.object(strategy, "fallback_wait", return_value=4.0) as mock_fallback:
            wait_time = strategy(retry_state)
            assert wait_time == 4.0
            mock_fallback.assert_called_once_with(retry_state)

    def test_fallback_when_retry_after_is_none(self):
        from uipath.llm_client.utils.retry import wait_retry_after_with_fallback

        strategy = wait_retry_after_with_fallback(initial=1, max=60, exp_base=2, jitter=0)

        mock_outcome = MagicMock()
        mock_outcome.failed = True
        exc = MagicMock(spec=UiPathRateLimitError)
        exc.retry_after = None
        mock_outcome.exception.return_value = exc

        retry_state = MagicMock()
        retry_state.outcome = mock_outcome

        with patch.object(strategy, "fallback_wait", return_value=2.0):
            wait_time = strategy(retry_state)
            assert wait_time == 2.0

    def test_fallback_when_no_outcome(self):
        from uipath.llm_client.utils.retry import wait_retry_after_with_fallback

        strategy = wait_retry_after_with_fallback(initial=1, max=60, exp_base=2, jitter=0)

        retry_state = MagicMock()
        retry_state.outcome = None

        with patch.object(strategy, "fallback_wait", return_value=1.0):
            wait_time = strategy(retry_state)
            assert wait_time == 1.0


class TestBuildRetryer:
    """Tests for _build_retryer function."""

    def test_returns_none_for_zero_retries(self):
        from uipath.llm_client.utils.retry import _build_retryer

        result = _build_retryer(max_retries=0, retry_config=None, logger=None)
        assert result is None

    def test_returns_none_for_negative_retries(self):
        from uipath.llm_client.utils.retry import _build_retryer

        result = _build_retryer(max_retries=-1, retry_config=None, logger=None)
        assert result is None

    def test_returns_retrying_for_sync_mode(self):
        from tenacity import Retrying

        from uipath.llm_client.utils.retry import _build_retryer

        result = _build_retryer(max_retries=3, retry_config=None, logger=None, async_mode=False)
        assert isinstance(result, Retrying)

    def test_returns_async_retrying_for_async_mode(self):
        from tenacity import AsyncRetrying

        from uipath.llm_client.utils.retry import _build_retryer

        result = _build_retryer(max_retries=3, retry_config=None, logger=None, async_mode=True)
        assert isinstance(result, AsyncRetrying)

    def test_with_custom_config(self):
        from tenacity import Retrying

        from uipath.llm_client.utils.retry import _build_retryer

        config: RetryConfig = {
            "initial_delay": 0.5,
            "max_delay": 5.0,
            "exp_base": 3.0,
            "jitter": 0.1,
            "retry_on_exceptions": (UiPathRateLimitError,),
        }
        result = _build_retryer(max_retries=2, retry_config=config, logger=None)
        assert isinstance(result, Retrying)

    def test_with_logger_adds_before_sleep(self):
        from uipath.llm_client.utils.retry import _build_retryer

        logger = logging.getLogger("test_retry_logger")
        result = _build_retryer(max_retries=2, retry_config=None, logger=logger)
        assert result is not None
        assert result.before_sleep is not None


class TestRetryOn504EndToEnd:
    """End-to-end coverage that a 504 response actually triggers the retry loop.

    The other test classes verify the *configuration* (default exception set,
    retryer wiring, wait math). These tests drive a real request through
    ``RetryableHTTPTransport.handle_request`` / ``handle_async_request`` and
    assert the underlying call fires ``max_retries`` times before the final 504
    response is returned.
    """

    def test_sync_504_retries_max_retries_times_then_returns_response(self):
        calls = 0

        def fake_504(self: httpx.HTTPTransport, request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            return httpx.Response(504, content=b"{}", request=request)

        client = UiPathHttpxClient(
            base_url="https://example.com",
            max_retries=3,
            retry_config=_NO_DELAY_CONFIG,
        )
        try:
            with patch.object(httpx.HTTPTransport, "handle_request", fake_504):
                response = client.post("/anything", json={})
        finally:
            client.close()

        assert calls == 3
        assert response.status_code == 504

    def test_sync_max_retries_zero_makes_exactly_one_call(self):
        calls = 0

        def fake_504(self: httpx.HTTPTransport, request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            return httpx.Response(504, content=b"{}", request=request)

        client = UiPathHttpxClient(base_url="https://example.com", max_retries=0)
        try:
            with patch.object(httpx.HTTPTransport, "handle_request", fake_504):
                response = client.post("/anything", json={})
        finally:
            client.close()

        assert calls == 1
        assert response.status_code == 504

    @pytest.mark.asyncio
    async def test_async_504_retries_max_retries_times_then_returns_response(self):
        calls = 0

        async def fake_504(
            self: httpx.AsyncHTTPTransport, request: httpx.Request
        ) -> httpx.Response:
            nonlocal calls
            calls += 1
            return httpx.Response(504, content=b"{}", request=request)

        client = UiPathHttpxAsyncClient(
            base_url="https://example.com",
            max_retries=3,
            retry_config=_NO_DELAY_CONFIG,
        )
        try:
            with patch.object(httpx.AsyncHTTPTransport, "handle_async_request", fake_504):
                response = await client.post("/anything", json={})
        finally:
            await client.aclose()

        assert calls == 3
        assert response.status_code == 504


class TestLegacyParityEndToEnd:
    """End-to-end coverage for the legacy-parity retry behaviors: default
    5-attempt budget, Retry-After forcing retries on any status, 524, and
    connection-error retries."""

    @staticmethod
    def _counting_handler(status: int, headers: dict[str, str] | None = None):
        calls = {"n": 0}

        def handler(self: httpx.HTTPTransport, request: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            return httpx.Response(status, content=b"{}", headers=headers, request=request)

        return calls, handler

    def test_default_budget_is_5_attempts(self):
        calls, handler = self._counting_handler(504)
        client = UiPathHttpxClient(base_url="https://example.com", retry_config=_NO_DELAY_CONFIG)
        try:
            with patch.object(httpx.HTTPTransport, "handle_request", handler):
                response = client.post("/anything", json={})
        finally:
            client.close()

        assert calls["n"] == 5
        assert response.status_code == 504

    def test_retry_after_forces_retry_on_non_retryable_status(self):
        """A 403 carrying Retry-After is an explicit server retry request."""
        calls, handler = self._counting_handler(403, headers={"Retry-After": "0"})
        client = UiPathHttpxClient(
            base_url="https://example.com", max_retries=3, retry_config=_NO_DELAY_CONFIG
        )
        try:
            with patch.object(httpx.HTTPTransport, "handle_request", handler):
                response = client.post("/anything", json={})
        finally:
            client.close()

        assert calls["n"] == 3
        assert response.status_code == 403

    def test_plain_403_is_not_retried(self):
        calls, handler = self._counting_handler(403)
        client = UiPathHttpxClient(
            base_url="https://example.com", max_retries=3, retry_config=_NO_DELAY_CONFIG
        )
        try:
            with patch.object(httpx.HTTPTransport, "handle_request", handler):
                response = client.post("/anything", json={})
        finally:
            client.close()

        assert calls["n"] == 1
        assert response.status_code == 403

    def test_524_is_retried(self):
        calls, handler = self._counting_handler(524)
        client = UiPathHttpxClient(
            base_url="https://example.com", max_retries=3, retry_config=_NO_DELAY_CONFIG
        )
        try:
            with patch.object(httpx.HTTPTransport, "handle_request", handler):
                response = client.post("/anything", json={})
        finally:
            client.close()

        assert calls["n"] == 3
        assert response.status_code == 524

    @pytest.mark.parametrize(("retry_after", "expected_sleep"), [("600", 600.0), ("900", 600.0)])
    def test_default_config_waits_retry_after_up_to_600_seconds(
        self, retry_after: str, expected_sleep: float
    ):
        calls, handler = self._counting_handler(429, headers={"Retry-After": retry_after})
        client = UiPathHttpxClient(base_url="https://example.com", max_retries=2)
        try:
            with (
                patch.object(httpx.HTTPTransport, "handle_request", handler),
                patch("tenacity.nap.time.sleep") as sleep,
            ):
                client.post("/anything", json={})
        finally:
            client.close()

        assert calls["n"] == 2
        sleep.assert_called_once_with(expected_sleep)

    def test_connect_error_is_retried_then_raised(self):
        calls = {"n": 0}

        def raise_connect_error(
            self: httpx.HTTPTransport, request: httpx.Request
        ) -> httpx.Response:
            calls["n"] += 1
            raise httpx.ConnectError("connection refused", request=request)

        client = UiPathHttpxClient(
            base_url="https://example.com", max_retries=3, retry_config=_NO_DELAY_CONFIG
        )
        try:
            with patch.object(httpx.HTTPTransport, "handle_request", raise_connect_error):
                with pytest.raises(httpx.ConnectError):
                    client.post("/anything", json={})
        finally:
            client.close()

        assert calls["n"] == 3

    def test_remote_protocol_error_is_retried_then_raised(self):
        """Connection reset mid-exchange (legacy Vertex retryer parity)."""
        calls = {"n": 0}

        def raise_remote_protocol_error(
            self: httpx.HTTPTransport, request: httpx.Request
        ) -> httpx.Response:
            calls["n"] += 1
            raise httpx.RemoteProtocolError("server disconnected", request=request)

        client = UiPathHttpxClient(
            base_url="https://example.com", max_retries=3, retry_config=_NO_DELAY_CONFIG
        )
        try:
            with patch.object(httpx.HTTPTransport, "handle_request", raise_remote_protocol_error):
                with pytest.raises(httpx.RemoteProtocolError):
                    client.post("/anything", json={})
        finally:
            client.close()

        assert calls["n"] == 3

    def test_pool_timeout_is_retried_then_raised(self):
        """PoolTimeout is covered via the TimeoutException base class
        (legacy Vertex retryer retried all httpx timeouts)."""
        calls = {"n": 0}

        def raise_pool_timeout(self: httpx.HTTPTransport, request: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            raise httpx.PoolTimeout("pool exhausted", request=request)

        client = UiPathHttpxClient(
            base_url="https://example.com", max_retries=3, retry_config=_NO_DELAY_CONFIG
        )
        try:
            with patch.object(httpx.HTTPTransport, "handle_request", raise_pool_timeout):
                with pytest.raises(httpx.PoolTimeout):
                    client.post("/anything", json={})
        finally:
            client.close()

        assert calls["n"] == 3

    def test_read_error_is_retried_then_raised(self):
        """A socket read that fails before the response headers (connection
        reset by peer) is retried like the other connection failures."""
        calls = {"n": 0}

        def raise_read_error(self: httpx.HTTPTransport, request: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            raise httpx.ReadError("", request=request)

        client = UiPathHttpxClient(
            base_url="https://example.com", max_retries=3, retry_config=_NO_DELAY_CONFIG
        )
        try:
            with patch.object(httpx.HTTPTransport, "handle_request", raise_read_error):
                with pytest.raises(httpx.ReadError):
                    client.post("/anything", json={})
        finally:
            client.close()

        assert calls["n"] == 3

    async def test_async_read_error_is_retried_then_succeeds(self):
        """The async transport (used by the agent runtime's LLM calls) retries a
        ReadError and returns the next attempt's response."""
        calls = {"n": 0}

        async def reset_once(
            self: httpx.AsyncHTTPTransport, request: httpx.Request
        ) -> httpx.Response:
            calls["n"] += 1
            if calls["n"] == 1:
                raise httpx.ReadError("", request=request)
            return httpx.Response(200, content=b"{}", request=request)

        client = UiPathHttpxAsyncClient(
            base_url="https://example.com", max_retries=3, retry_config=_NO_DELAY_CONFIG
        )
        try:
            with patch.object(httpx.AsyncHTTPTransport, "handle_async_request", reset_once):
                response = await client.post("/anything", json={})
        finally:
            await client.aclose()

        assert calls["n"] == 2
        assert response.status_code == 200


_OK_KEEP_ALIVE = b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\r\n{}"


def _read_request(conn: socket.socket) -> bool:
    """Read one HTTP/1.1 request (headers and Content-Length body).

    Returns False when the peer closed the connection before a request.
    """
    data = b""
    while b"\r\n\r\n" not in data:
        chunk = conn.recv(65536)
        if not chunk:
            return False
        data += chunk
    head, _, body = data.partition(b"\r\n\r\n")
    length = 0
    for line in head.split(b"\r\n")[1:]:
        name, _, value = line.partition(b":")
        if name.strip().lower() == b"content-length":
            length = int(value.strip())
    while len(body) < length:
        chunk = conn.recv(65536)
        if not chunk:
            return False
        body += chunk
    return True


class _ResetPooledConnectionServer:
    """HTTP/1.1 server on 127.0.0.1 that resets a pooled keep-alive connection.

    The first connection answers its first request with 200 and keep-alive, so
    the client pools it. The next request that arrives on that connection is
    read and then answered with a TCP RST (SO_LINGER 0), so the client fails
    while it waits for the response headers with ``[Errno 104] Connection
    reset by peer``. Every later connection answers every request with 200.
    """

    def __init__(self) -> None:
        self.requests = 0
        self.connections = 0
        self._listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._listener.bind(("127.0.0.1", 0))
        self._listener.listen()
        self._listener.settimeout(10)
        self.url = f"http://127.0.0.1:{self._listener.getsockname()[1]}"
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _serve(self) -> None:
        while True:
            try:
                conn, _ = self._listener.accept()
            except OSError:
                return
            self.connections += 1
            threading.Thread(
                target=self._handle, args=(conn, self.connections == 1), daemon=True
            ).start()

    def _handle(self, conn: socket.socket, reset_second_request: bool) -> None:
        conn.settimeout(10)
        served = 0
        try:
            while _read_request(conn):
                self.requests += 1
                served += 1
                if reset_second_request and served == 2:
                    conn.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
                    return
                conn.sendall(_OK_KEEP_ALIVE)
        except OSError:
            return
        finally:
            conn.close()

    def close(self) -> None:
        self._listener.close()


@pytest.fixture
def reset_server() -> Iterator[_ResetPooledConnectionServer]:
    server = _ResetPooledConnectionServer()
    try:
        yield server
    finally:
        server.close()


class TestPooledConnectionResetEndToEnd:
    """A real TCP reset of a pooled keep-alive connection (PC-5773).

    The LLM call is sent over a pooled connection that the peer has already
    reset; httpcore fails in ``_receive_response_headers`` and httpx raises
    ``httpx.ReadError``. The retry must open a fresh connection and succeed
    instead of failing the call on the first attempt.
    """

    async def test_async_reset_before_headers_is_retried_on_a_fresh_connection(
        self, reset_server: _ResetPooledConnectionServer
    ):
        client = UiPathHttpxAsyncClient(
            base_url=reset_server.url, max_retries=3, retry_config=_NO_DELAY_CONFIG
        )
        try:
            first = await client.post("/chat/completions", json={"n": 1})
            second = await client.post("/chat/completions", json={"n": 2})
        finally:
            await client.aclose()

        assert first.status_code == 200
        assert second.status_code == 200
        assert reset_server.requests == 3
        assert reset_server.connections == 2

    async def test_async_reset_before_headers_without_retry_raises_read_error(
        self, reset_server: _ResetPooledConnectionServer
    ):
        """Pins what the retry is for: the reset surfaces as ReadError, whose
        message is empty on the async (anyio) backend. Wrapped as a provider
        error, it still names the failure instead of an empty message."""
        client = UiPathHttpxAsyncClient(base_url=reset_server.url, max_retries=0)
        try:
            await client.post("/chat/completions", json={"n": 1})
            with pytest.raises(UiPathError) as info:
                with wrap_provider_errors():
                    await client.post("/chat/completions", json={"n": 2})
        finally:
            await client.aclose()

        assert isinstance(info.value.__cause__, httpx.ReadError)
        assert str(info.value.__cause__) == ""
        assert str(info.value) == "httpx.ReadError"
        assert info.value.detail == "httpx.ReadError"

    def test_sync_reset_before_headers_is_retried_on_a_fresh_connection(
        self, reset_server: _ResetPooledConnectionServer
    ):
        client = UiPathHttpxClient(
            base_url=reset_server.url, max_retries=3, retry_config=_NO_DELAY_CONFIG
        )
        try:
            first = client.post("/chat/completions", json={"n": 1})
            second = client.post("/chat/completions", json={"n": 2})
        finally:
            client.close()

        assert first.status_code == 200
        assert second.status_code == 200
        assert reset_server.requests == 3
        assert reset_server.connections == 2
