"""Authentication handler for UiPath Platform (AgentHub/Orchestrator)."""

import os
from collections.abc import AsyncGenerator, Generator
from threading import Lock

from httpx import Auth, Request, Response
from uipath.platform.constants import ENV_JOB_KEY, ENV_UIPATH_ACCESS_TOKEN
from uipath.platform.identity import IdentityService

from uipath.llm_client.settings.platform.job_token import (
    can_report_job_token,
    current_job_token,
    current_job_token_async,
)
from uipath.llm_client.settings.platform.settings import PlatformBaseSettings
from uipath.llm_client.settings.utils import SingletonMeta


class PlatformAuth(Auth, metaclass=SingletonMeta):
    """Bearer authentication handler with automatic token refresh.

    Clients share auth state by credentials and, for an environment-backed job
    token, by job. An environment-backed job token is replaced on each request by
    the job's current token, when uipath-platform can report it. A 401 can trigger
    a different job token, job token rotation or OAuth refresh.
    """

    @classmethod
    def _singleton_cache_key(cls, settings: PlatformBaseSettings) -> tuple:
        """Derive a cache key from the credentials so different settings get different instances."""
        return (
            settings.base_url,
            settings.organization_id,
            settings.tenant_id,
            settings.access_token.get_secret_value() if settings.access_token else None,
            settings._environment_token_job_key,
        )

    def __init__(
        self,
        settings: PlatformBaseSettings,
    ):
        self.base_url = settings.base_url
        self.client_id = settings.client_id
        self._environment_token_job_key = settings._environment_token_job_key
        self._job_token_lock = Lock()
        self.access_token: str | None = (
            settings.access_token.get_secret_value() if settings.access_token else None
        )
        self.refresh_token: str | None = (
            settings.refresh_token.get_secret_value() if settings.refresh_token else None
        )

    def get_access_token(self, refresh: bool = False) -> str | None:
        """Retrieve or refresh the access token.

        Returns None on failure instead of raising, so the request proceeds
        and the client receives the actual error response from the server.
        """
        if not refresh:
            return self.access_token

        if self.base_url is None or self.client_id is None or self.refresh_token is None:
            return None

        try:
            identity_service = IdentityService(self.base_url)
            new_token_data = identity_service.refresh_access_token(
                refresh_token=self.refresh_token,
                client_id=self.client_id,
            )
        except Exception:
            return None

        self.access_token = new_token_data.access_token
        self.refresh_token = new_token_data.refresh_token or self.refresh_token
        return self.access_token

    def _rotate_job_token(self, rejected_token: str | None) -> str | None:
        with self._job_token_lock:
            if os.getenv(ENV_JOB_KEY) != self._environment_token_job_key:
                return None
            replacement = os.getenv(ENV_UIPATH_ACCESS_TOKEN)
            if not replacement or replacement == rejected_token:
                return None
            self.access_token = replacement
            return replacement

    def _current_job_token(self) -> str | None:
        if self._environment_token_job_key is None:
            return None
        return self._keep(current_job_token(self._environment_token_job_key))

    async def _current_job_token_async(self) -> str | None:
        if self._environment_token_job_key is None:
            return None
        return self._keep(await current_job_token_async(self._environment_token_job_key))

    def _keep(self, job_token: str | None) -> str | None:
        if job_token:
            self.access_token = job_token
        return job_token

    def _reports_job_token(self) -> bool:
        job_key = self._environment_token_job_key
        return job_key is not None and can_report_job_token(job_key)

    def _replacement_token(self, rejected_token: str | None) -> str | None:
        if self._environment_token_job_key is not None:
            return self._rotate_job_token(rejected_token)
        return self.get_access_token(refresh=True)

    def _retry_token(self, rejected_token: str | None) -> str | None:
        if self._reports_job_token():
            return self._current_job_token()
        return self._replacement_token(rejected_token)

    async def _retry_token_async(self, rejected_token: str | None) -> str | None:
        if self._reports_job_token():
            return await self._current_job_token_async()
        return self._replacement_token(rejected_token)

    @staticmethod
    def _authorize(request: Request, token: str | None) -> None:
        if token:
            request.headers["Authorization"] = f"Bearer {token}"

    def auth_flow(self, request: Request) -> Generator[Request, Response, None]:
        """HTTPX auth flow that handles token refresh on authentication failures.

        On 401, retry once with a different job token, a replacement job token or a
        token obtained through OAuth refresh. Otherwise return the original response.
        """
        token = self._current_job_token() or self.get_access_token()
        self._authorize(request, token)
        response = yield request
        if response.status_code == 401:
            retry_token = self._retry_token(token)
            if retry_token and retry_token != token:
                self._authorize(request, retry_token)
                yield request

    async def async_auth_flow(self, request: Request) -> AsyncGenerator[Request, Response]:
        """``auth_flow`` for async clients, which get the job's token without blocking the loop."""
        token = await self._current_job_token_async() or self.get_access_token()
        self._authorize(request, token)
        response = yield request
        if response.status_code == 401:
            retry_token = await self._retry_token_async(token)
            if retry_token and retry_token != token:
                self._authorize(request, retry_token)
                yield request
