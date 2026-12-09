"""TCP keepalive socket options for the default UiPath transports.

A non-streamed LLM call sends no bytes while the model generates, which can
take more than 10 minutes. A stateful hop on the path (an egress NAT, a
firewall or a load balancer) can expire the idle flow in that time. The
response sent later is then dropped before it reaches the client, which waits
until its read timeout (PC-5772). TCP keepalive probes refresh the flow while
the call waits.

The probes stop only after ``_KEEPALIVE_IDLE_SECONDS +
_KEEPALIVE_INTERVAL_SECONDS * _KEEPALIVE_PROBE_COUNT`` = 960 seconds without
any answer, which is longer than the 895 second default request timeout. A
dead peer is still reported as the read timeout, which the retry transport
retries, rather than as a new connection error.
"""

import socket
from typing import Final

# (level, option, value), as httpx's ``socket_options`` takes it.
SocketOption = tuple[int, int, int]

_KEEPALIVE_IDLE_SECONDS: Final[int] = 60
_KEEPALIVE_INTERVAL_SECONDS: Final[int] = 60
_KEEPALIVE_PROBE_COUNT: Final[int] = 15


def get_tcp_keepalive_socket_options() -> list[SocketOption]:
    """Return socket options that enable TCP keepalive with short probe timers.

    The idle, interval and count options are included only where the platform
    defines them (macOS names the idle option ``TCP_KEEPALIVE``). Where none of
    them exists, only ``SO_KEEPALIVE`` is set and the OS default timers apply.
    """
    options: list[SocketOption] = [(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)]
    idle_option: int | None = getattr(socket, "TCP_KEEPIDLE", None)
    if idle_option is None:
        idle_option = getattr(socket, "TCP_KEEPALIVE", None)
    timers = (
        (idle_option, _KEEPALIVE_IDLE_SECONDS),
        (getattr(socket, "TCP_KEEPINTVL", None), _KEEPALIVE_INTERVAL_SECONDS),
        (getattr(socket, "TCP_KEEPCNT", None), _KEEPALIVE_PROBE_COUNT),
    )
    for option, value in timers:
        if option is not None:
            options.append((socket.IPPROTO_TCP, option, value))
    return options


__all__ = ["SocketOption", "get_tcp_keepalive_socket_options"]
