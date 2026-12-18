"""The job's current access token, as uipath-platform reports it."""

import os
from collections.abc import Callable
from typing import Any

from uipath.platform import common as platform_common
from uipath.platform.constants import (
    ENV_JOB_KEY,
    ENV_UIPATH_ACCESS_TOKEN,
    ENV_UNATTENDED_USER_ACCESS_TOKEN,
)


def current_job_token(job_key: str) -> str | None:
    """The token job ``job_key``'s host gave now, or None when it gave none."""
    get_access_token = _platform_call("get_access_token", job_key)
    if get_access_token is None:
        return None
    try:
        token = get_access_token()
    except Exception:
        return None
    return _host_answer(token, job_key)


def can_report_job_token(job_key: str) -> bool:
    """Whether uipath-platform can report job ``job_key``'s current token."""
    return _platform_call("get_access_token", job_key) is not None


async def current_job_token_async(job_key: str) -> str | None:
    """The token job ``job_key`` should send now, as ``current_job_token`` gives it."""
    get_access_token_async = _platform_call("get_access_token_async", job_key)
    if get_access_token_async is None:
        return None
    try:
        token = await get_access_token_async()
    except Exception:
        return None
    return _host_answer(token, job_key)


def _platform_call(name: str, job_key: str) -> Callable[..., Any] | None:
    # uipath-platform 0.3.47 adds get_access_token; with an older one the job keeps its starting token.
    if not _runs(job_key):
        return None
    return getattr(platform_common, name, None)


def _host_answer(token: str, job_key: str) -> str | None:
    # Without a host, uipath-platform answers with a token from the environment, and the client keeps its own.
    if not _runs(job_key) or token in _environment_tokens():
        return None
    return token


def _environment_tokens() -> set[str]:
    names = (ENV_UIPATH_ACCESS_TOKEN, ENV_UNATTENDED_USER_ACCESS_TOKEN)
    return {token for name in names if (token := os.getenv(name))}


def _runs(job_key: str) -> bool:
    # Checked again after a call: the process can start another job while one is out.
    return os.getenv(ENV_JOB_KEY) == job_key
