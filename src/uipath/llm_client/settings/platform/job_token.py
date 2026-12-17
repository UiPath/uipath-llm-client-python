"""The job's current access token, as uipath-platform reports it."""

import logging
import os
from collections.abc import Callable
from typing import Any

from uipath.platform import common as platform_common
from uipath.platform.constants import ENV_JOB_KEY

logger = logging.getLogger(__name__)


def current_job_token(job_key: str) -> str | None:
    """The token job ``job_key`` should send now, or None when it cannot be told.

    In a job connected to its host, uipath-platform asks the host on each call.
    """
    get_access_token = _platform_call("get_access_token", job_key)
    if get_access_token is None:
        return None
    try:
        return get_access_token()
    except Exception as error:
        return _no_answer(error)


def can_report_job_token(job_key: str) -> bool:
    """Whether uipath-platform can report job ``job_key``'s current token."""
    return _platform_call("get_access_token", job_key) is not None


async def current_job_token_async(job_key: str) -> str | None:
    """The token job ``job_key`` should send now, as ``current_job_token`` gives it."""
    get_access_token_async = _platform_call("get_access_token_async", job_key)
    if get_access_token_async is None:
        return None
    try:
        return await get_access_token_async()
    except Exception as error:
        return _no_answer(error)


def _platform_call(name: str, job_key: str) -> Callable[..., Any] | None:
    # uipath-platform 0.3.47 adds get_access_token; with an older one the job keeps its starting token.
    if os.getenv(ENV_JOB_KEY) != job_key:
        return None
    return getattr(platform_common, name, None)


def _no_answer(error: Exception) -> None:
    logger.warning(
        "Could not get the job's current access token (%s: %s); sending the token the client holds.",
        type(error).__name__,
        error,
    )
