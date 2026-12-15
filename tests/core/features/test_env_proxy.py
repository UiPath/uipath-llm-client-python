"""Tests for proxy handling of the default retry transport."""

import io
import threading
import urllib.request
from collections.abc import AsyncIterator, Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest

from uipath.llm_client.httpx_client import UiPathHttpxAsyncClient, UiPathHttpxClient
from uipath.llm_client.utils.retry import RetryableAsyncHTTPTransport, RetryableHTTPTransport

_PROXY_VARS = (
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "NO_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
    "no_proxy",
)
_TARGET = "http://llm-gateway.unresolvable.invalid/ping"
_NO_DELAY = {"initial_delay": 0, "max_delay": 0, "jitter": 0}
_ONE_CONNECTION = httpx.Limits(max_connections=1)


@pytest.fixture(autouse=True)
def clean_proxy_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _PROXY_VARS:
        monkeypatch.delenv(name, raising=False)
    # httpx falls back to OS proxy settings (Windows registry, macOS System
    # Configuration) when no proxy env var is set; read only the environment.
    monkeypatch.setattr("httpx._utils.getproxies", urllib.request.getproxies_environment)


def _mount_transports(client: httpx.Client | httpx.AsyncClient) -> dict[str, object]:
    return {pattern.pattern: transport for pattern, transport in client._mounts.items()}


class _ForwardProxy:
    def __init__(
        self,
        fail_first: int = 0,
        fail_status: int = 503,
        fail_headers: dict[str, str] | None = None,
        fail_body: bytes = b"",
    ) -> None:
        self.requests: list[str] = []
        self.bodies: list[bytes] = []
        self.fail_first = fail_first
        self.fail_status = fail_status
        self.fail_headers = fail_headers or {}
        self.fail_body = fail_body
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                outer.bodies.append(self.read_body())
                self.do_GET()

            def read_body(self) -> bytes:
                if "Content-Length" in self.headers:
                    return self.rfile.read(int(self.headers["Content-Length"]))
                chunks: list[bytes] = []
                while size := int(self.rfile.readline(), 16):
                    chunks.append(self.rfile.read(size))
                    self.rfile.readline()
                self.rfile.readline()
                return b"".join(chunks)

            def do_GET(self) -> None:
                outer.requests.append(self.path)
                if len(outer.requests) <= outer.fail_first:
                    self.send_response(outer.fail_status)
                    for name, value in outer.fail_headers.items():
                        self.send_header(name, value)
                    self.send_header("Content-Length", str(len(outer.fail_body)))
                    self.end_headers()
                    self.wfile.write(outer.fail_body)
                    return
                body = b"via-proxy"
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: object) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def forward_proxy() -> Iterator[_ForwardProxy]:
    proxy = _ForwardProxy()
    yield proxy
    proxy.close()


@pytest.fixture
def flaky_forward_proxy() -> Iterator[_ForwardProxy]:
    proxy = _ForwardProxy(fail_first=1)
    yield proxy
    proxy.close()


@pytest.fixture
def retry_after_forward_proxy() -> Iterator[_ForwardProxy]:
    proxy = _ForwardProxy(fail_first=1, fail_status=429, fail_headers={"Retry-After": "0"})
    yield proxy
    proxy.close()


@pytest.fixture
def exhausted_forward_proxy() -> Iterator[_ForwardProxy]:
    proxy = _ForwardProxy(fail_first=100, fail_body=b"upstream-overloaded")
    yield proxy
    proxy.close()


class TestTransportSetup:
    def test_sync_env_proxy_mounts_retry_transports(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:3128")
        with UiPathHttpxClient(max_retries=2) as client:
            mounts = _mount_transports(client)
            assert isinstance(mounts["https://"], RetryableHTTPTransport)
            assert mounts["https://"].retryer is not None  # type: ignore[attr-defined]
            assert isinstance(client._transport, RetryableHTTPTransport)

    async def test_async_env_proxy_mounts_retry_transports(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:3128")
        client = UiPathHttpxAsyncClient(max_retries=2)
        mounts = _mount_transports(client)
        assert isinstance(mounts["https://"], RetryableAsyncHTTPTransport)
        assert mounts["https://"].retryer is not None  # type: ignore[attr-defined]
        assert isinstance(client._transport, RetryableAsyncHTTPTransport)
        await client.aclose()

    def test_env_proxy_matches_plain_httpx_mounts(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:3128")
        monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:3128")
        monkeypatch.setenv("ALL_PROXY", "http://127.0.0.1:3129")
        monkeypatch.setenv(
            "NO_PROXY", "internal.example.com,.corp.example.com,10.0.0.0/8,localhost"
        )
        with UiPathHttpxClient() as client, httpx.Client() as plain:
            assert set(_mount_transports(client)) == set(_mount_transports(plain))

    def test_no_proxy_entries_are_direct(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:3128")
        monkeypatch.setenv("NO_PROXY", "internal.example.com")
        with UiPathHttpxClient() as client:
            assert client._transport_for_url(httpx.URL("https://internal.example.com")) is (
                client._transport
            )
            assert client._transport_for_url(httpx.URL("https://other.example.com")) is not (
                client._transport
            )

    def test_no_proxy_wildcard_disables_proxy(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:3128")
        monkeypatch.setenv("NO_PROXY", "*")
        with UiPathHttpxClient() as client:
            assert _mount_transports(client) == {}

    def test_trust_env_false_ignores_env_proxy(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:3128")
        with UiPathHttpxClient(trust_env=False) as client:
            assert _mount_transports(client) == {}
            assert isinstance(client._transport, RetryableHTTPTransport)

    async def test_async_trust_env_false_ignores_env_proxy(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:3128")
        client = UiPathHttpxAsyncClient(trust_env=False)
        assert _mount_transports(client) == {}
        await client.aclose()

    def test_explicit_transport_ignores_env_proxy(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:3128")
        custom = httpx.HTTPTransport()
        with UiPathHttpxClient(transport=custom) as client:
            assert client._transport is custom
            assert _mount_transports(client) == {}

    def test_explicit_proxy_wins_over_env(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:3128")
        with UiPathHttpxClient(proxy="http://127.0.0.1:4000") as client:
            mounts = _mount_transports(client)
            assert set(mounts) == {"all://"}
            assert isinstance(mounts["all://"], RetryableHTTPTransport)

    def test_explicit_mounts_are_kept(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:3128")
        custom = httpx.HTTPTransport()
        with UiPathHttpxClient(mounts={"https://": custom}) as client:
            assert _mount_transports(client)["https://"] is custom

    def test_settings_reach_retry_transport(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:3128")
        with UiPathHttpxClient(limits=httpx.Limits(max_connections=3), http1=False) as client:
            for transport in (client._transport, _mount_transports(client)["https://"]):
                pool = transport._pool  # type: ignore[attr-defined]
                assert pool._max_connections == 3
                assert pool._http1 is False

    def test_no_env_proxy_means_no_mounts(self):
        with UiPathHttpxClient() as client:
            assert _mount_transports(client) == {}
            assert isinstance(client._transport, RetryableHTTPTransport)

    def test_os_proxy_is_used_like_plain_httpx(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr("httpx._utils.getproxies", lambda: {"https": "http://127.0.0.1:3128"})
        with UiPathHttpxClient() as client, httpx.Client() as plain:
            mounts = _mount_transports(client)
            assert set(mounts) == set(_mount_transports(plain)) == {"https://"}
            assert isinstance(mounts["https://"], RetryableHTTPTransport)
            assert isinstance(client._transport, RetryableHTTPTransport)


class TestThroughForwardProxy:
    def test_sync_request_goes_through_env_proxy(
        self, monkeypatch: pytest.MonkeyPatch, forward_proxy: _ForwardProxy
    ):
        monkeypatch.setenv("HTTP_PROXY", forward_proxy.url)
        with UiPathHttpxClient(max_retries=0) as client:
            response = client.get(_TARGET)
        assert response.status_code == 200
        assert response.text == "via-proxy"
        assert forward_proxy.requests == [_TARGET]

    async def test_async_request_goes_through_env_proxy(
        self, monkeypatch: pytest.MonkeyPatch, forward_proxy: _ForwardProxy
    ):
        monkeypatch.setenv("HTTP_PROXY", forward_proxy.url)
        async with UiPathHttpxAsyncClient(max_retries=0) as client:
            response = await client.get(_TARGET)
        assert response.status_code == 200
        assert response.text == "via-proxy"
        assert forward_proxy.requests == [_TARGET]

    def test_sync_no_proxy_bypasses_proxy(
        self, monkeypatch: pytest.MonkeyPatch, forward_proxy: _ForwardProxy
    ):
        monkeypatch.setenv("HTTP_PROXY", forward_proxy.url)
        monkeypatch.setenv("NO_PROXY", "unresolvable.invalid")
        with UiPathHttpxClient(max_retries=0) as client:
            with pytest.raises(httpx.ConnectError):
                client.get(_TARGET)
        assert forward_proxy.requests == []

    def test_sync_trust_env_false_bypasses_proxy(
        self, monkeypatch: pytest.MonkeyPatch, forward_proxy: _ForwardProxy
    ):
        monkeypatch.setenv("HTTP_PROXY", forward_proxy.url)
        with UiPathHttpxClient(max_retries=0, trust_env=False) as client:
            with pytest.raises(httpx.ConnectError):
                client.get(_TARGET)
        assert forward_proxy.requests == []

    def test_sync_explicit_proxy(self, forward_proxy: _ForwardProxy):
        with UiPathHttpxClient(max_retries=0, proxy=forward_proxy.url) as client:
            assert client.get(_TARGET).text == "via-proxy"

    def test_sync_retries_through_env_proxy(
        self, monkeypatch: pytest.MonkeyPatch, flaky_forward_proxy: _ForwardProxy
    ):
        monkeypatch.setenv("HTTP_PROXY", flaky_forward_proxy.url)
        with UiPathHttpxClient(
            max_retries=2,
            retry_config=_NO_DELAY,  # type: ignore[arg-type]
            limits=_ONE_CONNECTION,
        ) as client:
            response = client.get(_TARGET)
        assert response.status_code == 200
        assert len(flaky_forward_proxy.requests) == 2

    async def test_async_retries_through_env_proxy(
        self, monkeypatch: pytest.MonkeyPatch, flaky_forward_proxy: _ForwardProxy
    ):
        monkeypatch.setenv("HTTP_PROXY", flaky_forward_proxy.url)
        async with UiPathHttpxAsyncClient(
            max_retries=2,
            retry_config=_NO_DELAY,  # type: ignore[arg-type]
            limits=_ONE_CONNECTION,
        ) as client:
            response = await client.get(_TARGET)
        assert response.status_code == 200
        assert len(flaky_forward_proxy.requests) == 2

    @pytest.mark.parametrize(
        "request_kwargs",
        [
            {"json": {"key": "value"}},
            {"content": b"body"},
            {"data": {"key": "value"}},
        ],
        ids=["json", "bytes", "form"],
    )
    def test_sync_replayable_body_is_retried(
        self, flaky_forward_proxy: _ForwardProxy, request_kwargs: dict[str, object]
    ):
        with UiPathHttpxClient(
            max_retries=2,
            retry_config=_NO_DELAY,  # type: ignore[arg-type]
            proxy=flaky_forward_proxy.url,
        ) as client:
            response = client.post(_TARGET, **request_kwargs)  # type: ignore[arg-type]
        assert response.status_code == 200
        first, second = flaky_forward_proxy.bodies
        assert first == second != b""

    @pytest.mark.parametrize(
        "request_kwargs",
        [
            lambda: {"content": (chunk for chunk in [b"body"])},
            lambda: {"content": iter([b"body"])},
            lambda: {"content": io.BytesIO(b"body")},
            lambda: {"files": {"file": io.BytesIO(b"body")}},
        ],
        ids=["generator", "iterator", "file", "multipart"],
    )
    def test_sync_streamed_body_is_not_retried(
        self,
        flaky_forward_proxy: _ForwardProxy,
        request_kwargs: Callable[[], dict[str, object]],
    ):
        with UiPathHttpxClient(
            max_retries=2,
            retry_config=_NO_DELAY,  # type: ignore[arg-type]
            proxy=flaky_forward_proxy.url,
        ) as client:
            response = client.post(_TARGET, **request_kwargs())  # type: ignore[arg-type]
        assert response.status_code == 503
        assert len(flaky_forward_proxy.bodies) == 1

    async def test_async_streamed_body_is_not_retried(self, flaky_forward_proxy: _ForwardProxy):
        async def body() -> AsyncIterator[bytes]:
            yield b"body"

        async with UiPathHttpxAsyncClient(
            max_retries=2,
            retry_config=_NO_DELAY,  # type: ignore[arg-type]
            proxy=flaky_forward_proxy.url,
        ) as client:
            response = await client.post(_TARGET, content=body())
        assert response.status_code == 503
        assert flaky_forward_proxy.bodies == [b"body"]

    def test_sync_retry_after_response_is_released(self, retry_after_forward_proxy: _ForwardProxy):
        with UiPathHttpxClient(
            max_retries=2,
            retry_config=_NO_DELAY,  # type: ignore[arg-type]
            proxy=retry_after_forward_proxy.url,
            limits=_ONE_CONNECTION,
        ) as client:
            response = client.get(_TARGET)
        assert response.status_code == 200
        assert len(retry_after_forward_proxy.requests) == 2

    async def test_async_retry_after_response_is_released(
        self, retry_after_forward_proxy: _ForwardProxy
    ):
        async with UiPathHttpxAsyncClient(
            max_retries=2,
            retry_config=_NO_DELAY,  # type: ignore[arg-type]
            proxy=retry_after_forward_proxy.url,
            limits=_ONE_CONNECTION,
        ) as client:
            response = await client.get(_TARGET)
        assert response.status_code == 200
        assert len(retry_after_forward_proxy.requests) == 2

    def test_sync_final_error_response_stays_readable(self, exhausted_forward_proxy: _ForwardProxy):
        with UiPathHttpxClient(
            max_retries=3,
            retry_config=_NO_DELAY,  # type: ignore[arg-type]
            proxy=exhausted_forward_proxy.url,
            limits=_ONE_CONNECTION,
        ) as client:
            response = client.get(_TARGET)
        assert response.status_code == 503
        assert response.content == b"upstream-overloaded"
        assert len(exhausted_forward_proxy.requests) == 3

    async def test_async_final_error_response_stays_readable(
        self, exhausted_forward_proxy: _ForwardProxy
    ):
        async with UiPathHttpxAsyncClient(
            max_retries=3,
            retry_config=_NO_DELAY,  # type: ignore[arg-type]
            proxy=exhausted_forward_proxy.url,
            limits=_ONE_CONNECTION,
        ) as client:
            response = await client.get(_TARGET)
        assert response.status_code == 503
        assert response.content == b"upstream-overloaded"
        assert len(exhausted_forward_proxy.requests) == 3

    def test_sync_body_read_into_memory_is_retried(self, flaky_forward_proxy: _ForwardProxy):
        with UiPathHttpxClient(
            max_retries=2,
            retry_config=_NO_DELAY,  # type: ignore[arg-type]
            proxy=flaky_forward_proxy.url,
            event_hooks={"request": [lambda request: request.read()]},
        ) as client:
            response = client.post(_TARGET, content=(chunk for chunk in [b"body"]))
        assert response.status_code == 200
        assert flaky_forward_proxy.bodies == [b"body", b"body"]

    async def test_async_body_read_into_memory_is_retried(self, flaky_forward_proxy: _ForwardProxy):
        async def read_request(request: httpx.Request) -> None:
            await request.aread()

        async def body() -> AsyncIterator[bytes]:
            yield b"body"

        async with UiPathHttpxAsyncClient(
            max_retries=2,
            retry_config=_NO_DELAY,  # type: ignore[arg-type]
            proxy=flaky_forward_proxy.url,
            event_hooks={"request": [read_request]},
        ) as client:
            response = await client.post(_TARGET, content=body())
        assert response.status_code == 200
        assert flaky_forward_proxy.bodies == [b"body", b"body"]

    @pytest.mark.parametrize(
        "request_kwargs",
        [
            {"json": {"key": "value"}},
            {"content": b"body"},
            {"data": {"key": "value"}},
        ],
        ids=["json", "bytes", "form"],
    )
    async def test_async_replayable_body_is_retried(
        self, flaky_forward_proxy: _ForwardProxy, request_kwargs: dict[str, object]
    ):
        async with UiPathHttpxAsyncClient(
            max_retries=2,
            retry_config=_NO_DELAY,  # type: ignore[arg-type]
            proxy=flaky_forward_proxy.url,
        ) as client:
            response = await client.post(_TARGET, **request_kwargs)  # type: ignore[arg-type]
        assert response.status_code == 200
        first, second = flaky_forward_proxy.bodies
        assert first == second != b""
