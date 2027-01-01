"""Read-only HTTP client for the public Oelala API."""

from __future__ import annotations

import json
from typing import Any, Dict, Mapping, Optional
from urllib.parse import urlsplit

import httpx

from ._version import __version__

DEFAULT_BASE_URL = "https://api.oelala.xyz"
DEFAULT_TIMEOUT_SECONDS = 30.0
USER_AGENT = f"oelala-cli/{__version__}"


class OelalaCliError(Exception):
    """Base class for errors reported to the user without a traceback."""


class InvalidBaseUrlError(OelalaCliError):
    """The configured API base URL is not a usable http(s) URL."""


class UsageError(OelalaCliError):
    """Invalid command usage or configuration (exit code 2)."""


class ApiError(OelalaCliError):
    """The API returned an HTTP error response."""

    def __init__(self, method: str, path: str, status_code: int, detail: str) -> None:
        self.method = method
        self.path = path
        self.status_code = status_code
        self.detail = detail
        super().__init__(f"{method} {path} failed: HTTP {status_code}: {detail}")


def normalize_base_url(value: str) -> str:
    """Validate an API base URL and strip trailing slashes, keeping a path prefix."""
    candidate = (value or "").strip().rstrip("/")
    if not candidate:
        raise InvalidBaseUrlError("API base URL is empty")
    if any(char.isspace() for char in candidate):
        raise InvalidBaseUrlError("API base URL must not contain whitespace")
    try:
        parsed = urlsplit(candidate)
        parsed.port  # raises ValueError for non-numeric or out-of-range ports
        parsed_url = httpx.URL(candidate)
    except (ValueError, httpx.InvalidURL) as exc:
        raise InvalidBaseUrlError(
            f"API base URL must be a valid http(s) URL, got: {value!r}"
        ) from exc
    if (
        parsed.scheme not in ("http", "https")
        or not parsed.netloc
        or not parsed.hostname
        or not parsed_url.host
    ):
        raise InvalidBaseUrlError(
            f"API base URL must be an http(s) URL, got: {value!r}"
        )
    if parsed.username or parsed.password:
        raise InvalidBaseUrlError("API base URL must not contain credentials")
    if parsed.query or parsed.fragment:
        raise InvalidBaseUrlError(
            "API base URL must not contain a query string or fragment"
        )
    return candidate


def _error_detail(response: httpx.Response) -> str:
    """Extract a concise error detail from an HTTP error response."""
    try:
        data = response.json()
    except ValueError:
        text = " ".join(response.text.split())
        return text[:300] or response.reason_phrase or "no error detail"
    if isinstance(data, dict):
        detail = data.get("detail", data.get("message"))
        if detail is not None:
            if isinstance(detail, str):
                return detail
            return json.dumps(detail, ensure_ascii=False)[:500]
    return json.dumps(data, ensure_ascii=False)[:300]


class ReadOnlyApiClient:
    """Small client exposing only the public, read-only discovery endpoints."""

    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        *,
        transport: Optional[httpx.BaseTransport] = None,
    ) -> None:
        if not (timeout > 0):
            raise OelalaCliError("timeout must be greater than zero")
        self.base_url = normalize_base_url(base_url)
        self.timeout = float(timeout)
        self._client = httpx.Client(
            timeout=self.timeout,
            transport=transport,
            follow_redirects=True,
            headers={"Accept": "application/json", "User-Agent": USER_AGENT},
        )

    def __enter__(self) -> "ReadOnlyApiClient":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def close(self) -> None:
        self._client.close()

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: Optional[Mapping[str, str]] = None,
        json_body: Optional[Dict[str, Any]] = None,
        headers: Optional[Mapping[str, str]] = None,
    ) -> httpx.Response:
        url = f"{self.base_url}{path}"
        try:
            response = self._client.request(
                method,
                url,
                params=params,
                json=json_body,
                headers=headers,
            )
        except httpx.TimeoutException as exc:
            raise OelalaCliError(
                f"{method} {path} timed out after {self.timeout:g} seconds"
            ) from exc
        except httpx.HTTPError as exc:
            raise OelalaCliError(f"{method} {path} failed: {exc}") from exc
        if response.status_code >= 400:
            raise ApiError(method, path, response.status_code, _error_detail(response))
        return response

    def _request_json(
        self,
        method: str,
        path: str,
        *,
        params: Optional[Mapping[str, str]] = None,
        json_body: Optional[Dict[str, Any]] = None,
    ) -> Any:
        response = self._request(
            method,
            path,
            params=params,
            json_body=json_body,
        )
        try:
            return response.json()
        except ValueError as exc:
            raise OelalaCliError(
                f"{method} {path} returned a non-JSON response "
                f"(HTTP {response.status_code})"
            ) from exc

    def get_adapters(self) -> Dict[str, Any]:
        """Return the public ``GET /v2/adapters`` payload."""
        payload = self._request_json("GET", "/v2/adapters")
        if not isinstance(payload, dict) or not isinstance(payload.get("adapters"), list):
            raise OelalaCliError("GET /v2/adapters returned an unexpected payload")
        return payload

    def estimate(self, request: Mapping[str, Any]) -> Dict[str, Any]:
        """Price a request with public ``POST /v2/estimate`` (never executes)."""
        payload = self._request_json("POST", "/v2/estimate", json_body=dict(request))
        if not isinstance(payload, dict):
            raise OelalaCliError("POST /v2/estimate returned an unexpected payload")
        return payload

    def get_catalog(
        self,
        *,
        family: Optional[str] = None,
        role: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Read public ``GET /v2/catalog`` with optional server-side filters."""
        params: Dict[str, str] = {}
        if family:
            params["family"] = family
        if role:
            params["role"] = role
        payload = self._request_json("GET", "/v2/catalog", params=params or None)
        if not isinstance(payload, dict):
            raise OelalaCliError("GET /v2/catalog returned an unexpected payload")
        return payload

    def get_llms_txt(self) -> str:
        """Return the agent-facing index at ``GET /llms.txt``."""
        response = self._request(
            "GET",
            "/llms.txt",
            headers={"Accept": "text/plain"},
        )
        return response.text

    def get_openapi(self) -> Dict[str, Any]:
        """Return the runtime OpenAPI document at ``GET /openapi.json``."""
        payload = self._request_json("GET", "/openapi.json")
        if not isinstance(payload, dict):
            raise OelalaCliError("GET /openapi.json returned an unexpected payload")
        return payload
