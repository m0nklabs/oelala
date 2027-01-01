"""Read-only command-line discovery client for the public Oelala API."""

from ._version import __version__
from .client import (
    DEFAULT_BASE_URL,
    DEFAULT_TIMEOUT_SECONDS,
    ApiError,
    InvalidBaseUrlError,
    OelalaCliError,
    ReadOnlyApiClient,
    UsageError,
    normalize_base_url,
)

__all__ = [
    "DEFAULT_BASE_URL",
    "DEFAULT_TIMEOUT_SECONDS",
    "ApiError",
    "InvalidBaseUrlError",
    "OelalaCliError",
    "ReadOnlyApiClient",
    "UsageError",
    "__version__",
    "normalize_base_url",
]
