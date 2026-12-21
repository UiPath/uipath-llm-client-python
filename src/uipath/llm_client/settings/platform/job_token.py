"""The job's current access token, as its host gives it through uipath-platform."""

import os
from collections.abc import Callable
from typing import Any

from uipath.platform import common as platform_common
from uipath.platform.constants import ENV_JOB_KEY


def current_job_token(job_key: str) -> str | None:
    """The token job ``job_key``'s host gave now, or None when it gave none."""
    get_host_access_token = _platform_call("get_host_access_token", job_key)
    if get_host_access_token is None:
        return None
    try:
        token = get_host_access_token()
    except Exception:
        return None
    return token if _runs(job_key) else None


def can_report_job_token(job_key: str) -> bool:
    """Whether uipath-platform can report job ``job_key``'s current token."""
    return _platform_call("get_host_access_token", job_key) is not None


async def current_job_token_async(job_key: str) -> str | None:
    """The token job ``job_key`` should send now, as ``current_job_token`` gives it."""
    get_host_access_token_async = _platform_call("get_host_access_token_async", job_key)
    if get_host_access_token_async is None:
        return None
    try:
        token = await get_host_access_token_async()
    except Exception:
        return None
    return token if _runs(job_key) else None


def _platform_call(name: str, job_key: str) -> Callable[..., Any] | None:
    # uipath-platform 0.3.47 adds get_host_access_token; with an older one the client keeps its own token.
    if not _runs(job_key):
        return None
    return getattr(platform_common, name, None)


def _runs(job_key: str) -> bool:
    # Checked again after a call: the process can start another job while one is out.
    return os.getenv(ENV_JOB_KEY) == job_key
