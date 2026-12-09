"""Tests for the TCP keepalive socket options of the default transports (PC-5772).

A non-streamed LLM call that waits more than about 11 minutes for its response
was losing that response on an idle network hop. The default transports set
TCP keepalive so the connection is not idle while the model generates.
"""

import socket
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import httpx
import pytest

from uipath.llm_client.httpx_client import UiPathHttpxAsyncClient, UiPathHttpxClient
from uipath.llm_client.utils.retry import (
    RetryableAsyncHTTPTransport,
    RetryableHTTPTransport,
)
from uipath.llm_client.utils.tcp_keepalive import (
    _KEEPALIVE_IDLE_SECONDS,
    _KEEPALIVE_INTERVAL_SECONDS,
    _KEEPALIVE_PROBE_COUNT,
    get_tcp_keepalive_socket_options,
)

# The default request timeout used by uipath-langchain for LLM calls.
_DEFAULT_REQUEST_TIMEOUT_SECONDS = 895

_IDLE_OPTION: int | None = getattr(socket, "TCP_KEEPIDLE", None) or getattr(
    socket, "TCP_KEEPALIVE", None
)
_INTERVAL_OPTION: int | None = getattr(socket, "TCP_KEEPINTVL", None)
_COUNT_OPTION: int | None = getattr(socket, "TCP_KEEPCNT", None)


def _pool_socket_options(transport: Any) -> Any:
    return transport._pool._socket_options


def _assert_keepalive_socket(sock: socket.socket) -> None:
    assert sock.getsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE) != 0
    if _IDLE_OPTION is not None:
        assert sock.getsockopt(socket.IPPROTO_TCP, _IDLE_OPTION) == _KEEPALIVE_IDLE_SECONDS
    if _INTERVAL_OPTION is not None:
        assert sock.getsockopt(socket.IPPROTO_TCP, _INTERVAL_OPTION) == _KEEPALIVE_INTERVAL_SECONDS
    if _COUNT_OPTION is not None:
        assert sock.getsockopt(socket.IPPROTO_TCP, _COUNT_OPTION) == _KEEPALIVE_PROBE_COUNT


class _OkHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        body = b"ok"
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:
        pass


@pytest.fixture
def local_server_url() -> Iterator[str]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _OkHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


class TestKeepaliveSocketOptions:
    def test_enables_so_keepalive(self):
        assert (socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1) in get_tcp_keepalive_socket_options()

    def test_probes_start_well_before_the_observed_idle_drop(self):
        # Responses were lost after about 11 minutes idle, delivered at 530-654 s.
        assert _KEEPALIVE_IDLE_SECONDS <= 60
        if _IDLE_OPTION is not None:
            assert (
                socket.IPPROTO_TCP,
                _IDLE_OPTION,
                _KEEPALIVE_IDLE_SECONDS,
            ) in get_tcp_keepalive_socket_options()

    def test_dead_peer_detection_does_not_preempt_the_request_timeout(self):
        # A dead peer must still surface as the (retried) read timeout, not as
        # a keepalive ReadError before it.
        give_up_after = (
            _KEEPALIVE_IDLE_SECONDS + _KEEPALIVE_INTERVAL_SECONDS * _KEEPALIVE_PROBE_COUNT
        )
        assert give_up_after > _DEFAULT_REQUEST_TIMEOUT_SECONDS

    def test_every_option_is_accepted_by_a_real_socket(self):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            for option in get_tcp_keepalive_socket_options():
                sock.setsockopt(*option)
            _assert_keepalive_socket(sock)

    def test_missing_platform_timers_fall_back_to_so_keepalive(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        for name in ("TCP_KEEPIDLE", "TCP_KEEPALIVE", "TCP_KEEPINTVL", "TCP_KEEPCNT"):
            monkeypatch.delattr(socket, name, raising=False)
        assert get_tcp_keepalive_socket_options() == [(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)]


class TestTransportDefaults:
    @pytest.mark.parametrize("transport_cls", [RetryableHTTPTransport, RetryableAsyncHTTPTransport])
    def test_transport_defaults_to_keepalive(self, transport_cls: Any):
        transport = transport_cls(max_retries=1)
        assert _pool_socket_options(transport) == get_tcp_keepalive_socket_options()

    @pytest.mark.parametrize("transport_cls", [RetryableHTTPTransport, RetryableAsyncHTTPTransport])
    def test_explicit_socket_options_win(self, transport_cls: Any):
        custom = [(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)]
        transport = transport_cls(max_retries=1, socket_options=custom)
        assert _pool_socket_options(transport) == custom

    @pytest.mark.parametrize("transport_cls", [RetryableHTTPTransport, RetryableAsyncHTTPTransport])
    def test_socket_options_none_opts_out(self, transport_cls: Any):
        transport = transport_cls(max_retries=1, socket_options=None)
        assert _pool_socket_options(transport) is None

    def test_sync_client_default_transport_uses_keepalive(self):
        client = UiPathHttpxClient(base_url="https://example.com")
        assert _pool_socket_options(client._transport) == get_tcp_keepalive_socket_options()

    def test_async_client_default_transport_uses_keepalive(self):
        client = UiPathHttpxAsyncClient(base_url="https://example.com")
        assert _pool_socket_options(client._transport) == get_tcp_keepalive_socket_options()


class TestConnectedSocket:
    def test_sync_client_connection_has_keepalive(self, local_server_url: str):
        with UiPathHttpxClient(base_url=local_server_url, max_retries=0) as client:
            with client.stream("GET", "/") as response:
                assert response.status_code == 200
                stream: Any = response.extensions["network_stream"]
                _assert_keepalive_socket(stream.get_extra_info("socket"))

    async def test_async_client_connection_has_keepalive(self, local_server_url: str):
        async with UiPathHttpxAsyncClient(base_url=local_server_url, max_retries=0) as client:
            async with client.stream("GET", "/") as response:
                assert response.status_code == 200
                stream: Any = response.extensions["network_stream"]
                _assert_keepalive_socket(stream.get_extra_info("socket"))

    def test_plain_httpx_connection_has_no_keepalive(self, local_server_url: str):
        # Control: without our default the OS leaves SO_KEEPALIVE off, which is
        # why the idle connection could expire on the network path.
        with httpx.Client(base_url=local_server_url, trust_env=False) as client:
            with client.stream("GET", "/") as response:
                stream: Any = response.extensions["network_stream"]
                sock: socket.socket = stream.get_extra_info("socket")
                assert sock.getsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE) == 0
