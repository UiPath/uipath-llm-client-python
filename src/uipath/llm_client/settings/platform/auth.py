"""Authentication handler for UiPath Platform (AgentHub/Orchestrator)."""

import os
from collections.abc import Generator
from threading import Lock

from httpx import Auth, Request, Response
from uipath.platform.constants import ENV_JOB_KEY, ENV_UIPATH_ACCESS_TOKEN
from uipath.platform.identity import IdentityService

from uipath.llm_client.settings.platform.settings import PlatformBaseSettings
from uipath.llm_client.settings.utils import SingletonMeta


class PlatformAuth(Auth, metaclass=SingletonMeta):
    """Bearer authentication handler with automatic token refresh.

    Clients share auth state by credentials and, for an environment-backed job
    token, by job. A 401 can trigger job token rotation or OAuth refresh.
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

    def auth_flow(self, request: Request) -> Generator[Request, Response, None]:
        """HTTPX auth flow that handles token refresh on authentication failures.

        On 401, retry once with a replacement job token or a token obtained
        through OAuth refresh. Otherwise return the original response.
        """
        token = self.get_access_token()
        if token:
            request.headers["Authorization"] = f"Bearer {token}"
        response = yield request
        if response.status_code == 401:
            retry_token = (
                self._rotate_job_token(token)
                if self._environment_token_job_key is not None
                else self.get_access_token(refresh=True)
            )
            if retry_token:
                request.headers["Authorization"] = f"Bearer {retry_token}"
                yield request
