#!/usr/bin/env python3
"""Read-only Oelala MCP server over stdio.

Exposes a small, context-budgeted discovery surface for agents:

``list_adapters``  compact adapter rows from ``GET /v2/adapters`` (public)
``get_adapter``    one adapter with its full constraints
``estimate``       ``POST /v2/estimate`` (public; estimates only, never generates)
``get_llms_txt``   ``GET /llms.txt`` (public agent index)
``search_docs``    bounded snippets over ``/llms.txt``, the agent-facing part of
                   ``/openapi.json`` and local repository markdown docs
``retrieve_doc``   bounded document/operation content by id

Transport is MCP stdio: newline-delimited JSON-RPC 2.0 on stdin/stdout.  Stdout
carries protocol frames only; diagnostics go to stderr.  The server never reads
credentials, never sends ``Authorization``/``X-API-Key`` headers, calls only the
fixed public read-only endpoints above and filters raw ComfyUI/admin routes out
of the OpenAPI docs index.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, BinaryIO, Mapping
from urllib.parse import urlsplit

import httpx

SERVER_NAME = "oelala-mcp"
SERVER_VERSION = "0.1.0"

DEFAULT_BASE_URL = "https://api.oelala.xyz"
DEFAULT_TIMEOUT_SECONDS = 10.0
BASE_URL_ENV = "OELALA_API_BASE_URL"
TIMEOUT_ENV = "OELALA_MCP_TIMEOUT_SECONDS"
DOCS_ROOT_ENV = "OELALA_MCP_DOCS_ROOT"
LOG_LEVEL_ENV = "OELALA_MCP_LOG_LEVEL"

# MCP removed JSON-RPC batching in the 2025-06-18 revision; 2025-03-26 and 2024-11-05
# require batch support, which this server does not implement.  Advertise only the
# current non-batching revision so a client cannot negotiate a behavior we do not serve.
SUPPORTED_PROTOCOL_VERSIONS = ("2025-06-18",)
DEFAULT_PROTOCOL_VERSION = SUPPORTED_PROTOCOL_VERSIONS[0]

#: Fixed public read-only API paths.  User input never reaches this list.
PATH_ADAPTERS = "/v2/adapters"
PATH_ESTIMATE = "/v2/estimate"
PATH_LLMS = "/llms.txt"
PATH_OPENAPI = "/openapi.json"

OPERATIONS = (
    "generate",
    "transform",
    "edit",
    "upscale",
    "interpolate",
    "swap",
    "caption",
    "lipsync",
    "inpaint",
)
TARGET_TYPES = ("image", "video", "audio", "text")
COMPUTE_TARGETS = ("local", "cloud")

#: Only these OpenAPI surfaces are indexed/retrievable by the docs tools.  Raw
#: ComfyUI, admin, billing, user and storage routes are deliberately excluded so
#: the MCP docs surface never becomes a map of internal endpoints.
AGENT_OPENAPI_EXACT = ("/llms.txt", "/health", "/webhooks")
AGENT_OPENAPI_PREFIXES = ("/v2/", "/webhooks/", "/api/v1/", "/health/")

HTTP_METHODS = ("get", "post", "put", "patch", "delete", "options", "head", "trace")

MAX_RESPONSE_BYTES = 5_000_000
MAX_OPENAPI_BYTES = 5_000_000
ERROR_BODY_LIMIT_BYTES = 64_000
MAX_REPO_DOC_BYTES = 512_000
MAX_LIST_OUTPUT_CHARS = 6000
MAX_ADAPTER_OUTPUT_CHARS = 5000
MAX_ESTIMATE_OUTPUT_CHARS = 5000
MAX_LLMS_OUTPUT_CHARS = 8000
MAX_SEARCH_OUTPUT_CHARS = 5000
MAX_RETRIEVE_DEFAULT_CHARS = 4000
MAX_RETRIEVE_LIMIT_CHARS = 8000
MIN_RETRIEVE_CHARS = 200
MAX_SNIPPET_CHARS = 220
MAX_TITLE_CHARS = 140
MAX_FRAME_BYTES = 1_000_000
MAX_HEADER_BYTES = 65_536
OPENAPI_CACHE_TTL_SECONDS = 300.0
MAX_SEARCH_TOKENS = 12

logger = logging.getLogger("oelala_mcp")

INSTRUCTIONS = (
    "Read-only Oelala discovery server. It uses only public, unauthenticated endpoints: "
    "GET /v2/adapters, POST /v2/estimate (estimate only; never generates), GET /llms.txt "
    "and GET /openapi.json. Start with search_docs then retrieve_doc; use list_adapters/"
    "get_adapter for capabilities and estimate for credit cost. No API keys are read or sent, "
    "and raw ComfyUI, admin, billing and webhook actions are never exposed."
)


class ConfigError(ValueError):
    """Invalid server configuration (environment)."""


class DiscoveryError(Exception):
    """A user-facing discovery failure.  The message is safe to return to clients."""


class JsonRpcError(Exception):
    """A JSON-RPC protocol error returned as an error object."""

    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


def normalize_base_url(value: str) -> str:
    """Validate and normalize the Oelala API base URL.

    The value is configuration, never a credential: userinfo is rejected so no
    secret can be smuggled in through the URL, and query/fragment are rejected
    because only path concatenation is supported.
    """
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{BASE_URL_ENV} must be a non-empty http(s) URL")
    url = value.strip().rstrip("/")
    parsed = urlsplit(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ConfigError(
            f"{BASE_URL_ENV} must be an absolute http(s) URL (for example "
            f"{DEFAULT_BASE_URL})"
        )
    if parsed.username is not None or parsed.password is not None:
        raise ConfigError(f"{BASE_URL_ENV} must not contain credentials (userinfo)")
    if parsed.query or parsed.fragment:
        raise ConfigError(f"{BASE_URL_ENV} must not contain a query string or fragment")
    return url


def _parse_timeout(value: str | None) -> float:
    if value is None or not str(value).strip():
        return DEFAULT_TIMEOUT_SECONDS
    try:
        timeout = float(value)
    except (TypeError, ValueError):
        raise ConfigError(f"{TIMEOUT_ENV} must be a positive number of seconds") from None
    if not math.isfinite(timeout) or timeout <= 0:
        raise ConfigError(f"{TIMEOUT_ENV} must be a positive number of seconds")
    return timeout


def _default_docs_root() -> Path | None:
    """Repository root derived from this file (``mcp-server/oelala_mcp/server.py``)."""
    candidate = Path(__file__).resolve().parents[2]
    return candidate if (candidate / "docs").is_dir() else None


def _resolve_docs_root(env_value: str | None) -> Path | None:
    if env_value is None or not env_value.strip():
        return _default_docs_root()
    root = Path(env_value.strip()).expanduser()
    if not root.is_dir():
        raise ConfigError(f"{DOCS_ROOT_ENV} must point at an existing directory: {root}")
    return root


@dataclass(frozen=True)
class Config:
    """Validated server configuration."""

    base_url: str = DEFAULT_BASE_URL
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    docs_root: Path | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "base_url", normalize_base_url(self.base_url))
        if (
            isinstance(self.timeout_seconds, bool)
            or not isinstance(self.timeout_seconds, (int, float))
            or not math.isfinite(self.timeout_seconds)
            or self.timeout_seconds <= 0
        ):
            raise ConfigError(f"{TIMEOUT_ENV} must be a positive number of seconds")
        if self.docs_root is not None:
            root = Path(self.docs_root)
            if not root.is_dir():
                raise ConfigError(f"{DOCS_ROOT_ENV} must point at an existing directory: {root}")
            object.__setattr__(self, "docs_root", root)

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "Config":
        source = os.environ if env is None else env
        raw_timeout = source.get(TIMEOUT_ENV)
        timeout = _parse_timeout(raw_timeout)
        docs_root = _resolve_docs_root(source.get(DOCS_ROOT_ENV))
        return cls(
            base_url=normalize_base_url(source.get(BASE_URL_ENV) or DEFAULT_BASE_URL),
            timeout_seconds=timeout,
            docs_root=docs_root,
        )


# ---------------------------------------------------------------------------
# HTTP client (fixed public read-only paths only)
# ---------------------------------------------------------------------------


def _bounded_text(value: Any, limit: int) -> str:
    text = " ".join(str(value or "").split())
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 1)] + "…"


def _extract_error_detail(body: bytes) -> str:
    """Format an API error body (FastAPI ``detail`` shapes included) concisely."""
    text = body.decode("utf-8", errors="replace")
    try:
        data = json.loads(text)
    except ValueError:
        return _bounded_text(text, 300)
    if isinstance(data, dict):
        detail = data.get("detail", data.get("message", data.get("error")))
        if isinstance(detail, str):
            return _bounded_text(detail, 500)
        if isinstance(detail, list):
            parts = []
            for item in detail[:5]:
                if isinstance(item, dict):
                    loc = item.get("loc")
                    where = ".".join(str(p) for p in loc) if isinstance(loc, list) else ""
                    msg = _bounded_text(item.get("msg", ""), 160)
                    parts.append(f"{where}: {msg}" if where else msg)
                else:
                    parts.append(_bounded_text(item, 160))
            extra = f" (+{len(detail) - 5} more)" if len(detail) > 5 else ""
            return _bounded_text("; ".join(parts), 500) + extra
        if detail is not None:
            return _bounded_text(detail, 500)
    return _bounded_text(text, 300)


def _read_error_body(response: httpx.Response, limit: int = ERROR_BODY_LIMIT_BYTES) -> bytes:
    """Read at most ``limit`` decoded bytes of an error response and stop."""
    chunks: list[bytes] = []
    total = 0
    for chunk in response.iter_bytes():
        if not chunk:
            continue
        remaining = limit - total
        if remaining <= 0:
            break
        if len(chunk) > remaining:
            chunk = chunk[:remaining]
        chunks.append(chunk)
        total += len(chunk)
        if total >= limit:
            break
    return b"".join(chunks)


class DiscoveryClient:
    """Thin read-only client for the fixed public Oelala endpoints."""

    def __init__(self, config: Config, transport: httpx.BaseTransport | None = None) -> None:
        self.config = config
        self._http = httpx.Client(
            timeout=httpx.Timeout(config.timeout_seconds),
            transport=transport,
            headers={
                "Accept": "application/json, text/plain",
                "User-Agent": f"{SERVER_NAME}/{SERVER_VERSION}",
            },
        )
        self._openapi_cache: tuple[float, dict[str, Any]] | None = None

    def close(self) -> None:
        self._http.close()

    def _request(
        self,
        method: str,
        path: str,
        *,
        json_body: dict[str, Any] | None = None,
        max_bytes: int = MAX_RESPONSE_BYTES,
    ) -> bytes:
        """Stream a fixed public endpoint and return the body within ``max_bytes``.

        Success bodies are read incrementally and the stream is closed as soon as
        the decoded byte count exceeds ``max_bytes``; error bodies are read up to
        ``ERROR_BODY_LIMIT_BYTES`` for the message.  The context manager closes the
        response on every exit path.
        """
        url = f"{self.config.base_url}{path}"
        try:
            with self._http.stream(method, url, json=json_body) as response:
                if response.status_code >= 400:
                    status = response.status_code
                    detail = _extract_error_detail(_read_error_body(response))
                    suffix = f": {detail}" if detail else ""
                    if status == 404:
                        label = "Not found (HTTP 404)"
                    elif status == 422:
                        label = "Validation failed (HTTP 422)"
                    elif status == 400:
                        label = "Bad request (HTTP 400)"
                    elif status == 503:
                        label = "Service unavailable (HTTP 503)"
                    else:
                        label = f"Oelala API returned HTTP {status}"
                    raise DiscoveryError(f"{label} for {method} {path}{suffix}")
                declared_length = response.headers.get("content-length")
                if declared_length is not None:
                    try:
                        declared_bytes = int(declared_length)
                    except ValueError:
                        declared_bytes = None
                    if declared_bytes is not None and declared_bytes > max_bytes:
                        raise DiscoveryError(
                            f"Response from {method} {path} exceeded the {max_bytes}-byte "
                            "context budget and was refused."
                        )
                chunks: list[bytes] = []
                received = 0
                for chunk in response.iter_bytes():
                    if not chunk:
                        continue
                    received += len(chunk)
                    if received > max_bytes:
                        raise DiscoveryError(
                            f"Response from {method} {path} exceeded the {max_bytes}-byte "
                            "context budget and was refused."
                        )
                    chunks.append(chunk)
                return b"".join(chunks)
        except httpx.TimeoutException:
            raise DiscoveryError(
                f"Request {method} {path} timed out after "
                f"{self.config.timeout_seconds:g}s; the Oelala API did not respond in "
                f"time. Retry later or raise {TIMEOUT_ENV}."
            ) from None
        except httpx.RequestError as exc:
            raise DiscoveryError(
                f"Could not reach the Oelala API at {self.config.base_url} "
                f"({method} {path}): {type(exc).__name__}."
            ) from None

    @staticmethod
    def _parse_json(body: bytes, path: str) -> Any:
        try:
            return json.loads(body)
        except ValueError:
            raise DiscoveryError(
                f"Oelala API returned invalid JSON for {path}."
            ) from None

    def get_llms_txt(self) -> str:
        text = self._request("GET", PATH_LLMS).decode("utf-8", errors="replace")
        if not text.strip():
            raise DiscoveryError("Oelala API returned an empty /llms.txt document.")
        return text

    def get_adapters(self) -> dict[str, Any]:
        data = self._parse_json(self._request("GET", PATH_ADAPTERS), PATH_ADAPTERS)
        if not isinstance(data, dict) or not isinstance(data.get("adapters"), list):
            raise DiscoveryError(
                "Unexpected /v2/adapters response shape: expected an 'adapters' list."
            )
        return data

    def estimate(self, payload: dict[str, Any]) -> dict[str, Any]:
        data = self._parse_json(
            self._request("POST", PATH_ESTIMATE, json_body=payload), PATH_ESTIMATE
        )
        if not isinstance(data, dict):
            raise DiscoveryError(
                "Unexpected /v2/estimate response shape: expected a JSON object."
            )
        return data

    def get_openapi(self) -> dict[str, Any]:
        now = time.monotonic()
        if (
            self._openapi_cache is not None
            and now - self._openapi_cache[0] < OPENAPI_CACHE_TTL_SECONDS
        ):
            return self._openapi_cache[1]
        data = self._parse_json(
            self._request("GET", PATH_OPENAPI, max_bytes=MAX_OPENAPI_BYTES), PATH_OPENAPI
        )
        if not isinstance(data, dict) or not isinstance(data.get("paths"), dict):
            raise DiscoveryError(
                "Unexpected /openapi.json response shape: expected a 'paths' object."
            )
        self._openapi_cache = (now, data)
        return data


# ---------------------------------------------------------------------------
# Markdown / OpenAPI indexing helpers
# ---------------------------------------------------------------------------


HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
TOKEN_RE = re.compile(r"[a-z0-9_]+")
FENCE_RE = re.compile(r"^\s*(```|~~~)")


def _split_markdown(
    doc_id: str, kind: str, source_label: str, text: str
) -> list[dict[str, str]]:
    """Split markdown into heading-scoped sections (headings in fences ignored)."""
    entries: list[dict[str, str]] = []
    heading_stack: list[tuple[int, str]] = []
    current_title = source_label
    current_lines: list[str] = []
    in_fence = False

    def flush() -> None:
        body = "\n".join(current_lines).strip()
        if body:
            entries.append(
                {
                    "id": doc_id,
                    "kind": kind,
                    "title": current_title[:MAX_TITLE_CHARS],
                    "text": body,
                }
            )

    for line in text.splitlines():
        if FENCE_RE.match(line):
            in_fence = not in_fence
            current_lines.append(line)
            continue
        match = None if in_fence else HEADING_RE.match(line)
        if match:
            flush()
            current_lines = []
            level = len(match.group(1))
            heading = _bounded_text(match.group(2), 100)
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, heading))
            trail = " > ".join(item for _, item in heading_stack)
            current_title = f"{source_label} § {trail}"
        else:
            current_lines.append(line)
    flush()
    return entries


def _query_tokens(query: str) -> list[str]:
    tokens: list[str] = []
    for token in TOKEN_RE.findall(query.lower()):
        if len(token) < 2 and len(query.split()) > 1:
            continue
        if token not in tokens:
            tokens.append(token)
        if len(tokens) >= MAX_SEARCH_TOKENS:
            break
    return tokens


def _score_entry(tokens: list[str], entry: dict[str, str]) -> tuple[float, float]:
    """Return (coverage, raw score) for one indexed entry."""
    title = entry["title"].lower()
    text = entry["text"].lower()
    matched = 0
    score = 0.0
    for token in tokens:
        in_title = token in title
        count = text.count(token)
        if in_title or count:
            matched += 1
            score += 4.0 if in_title else 0.0
            score += min(count, 5)
    if matched == 0:
        return 0.0, 0.0
    phrase = " ".join(tokens)
    if len(tokens) > 1 and (phrase in title or phrase in text):
        score += 6.0
    return matched / len(tokens), score


def _snippet(tokens: list[str], entry: dict[str, str]) -> str:
    text = " ".join(entry["text"].split())
    lowered = text.lower()
    positions = [lowered.find(token) for token in tokens if token in lowered]
    positions = [pos for pos in positions if pos >= 0]
    start = max(0, min(positions) - 60) if positions else 0
    end = start + MAX_SNIPPET_CHARS
    snippet = text[start:end]
    if start > 0:
        snippet = "…" + snippet
    if end < len(text):
        snippet = snippet + "…"
    return snippet[:MAX_SNIPPET_CHARS]


def _is_agent_visible_openapi_path(path: str) -> bool:
    if not isinstance(path, str) or not path.startswith("/"):
        return False
    if path in AGENT_OPENAPI_EXACT:
        return True
    return path.startswith(AGENT_OPENAPI_PREFIXES)


def _openapi_entries(spec: dict[str, Any]) -> list[dict[str, str]]:
    """Index only agent-facing operations from the OpenAPI document."""
    entries: list[dict[str, str]] = []
    paths = spec.get("paths")
    if not isinstance(paths, dict):
        return entries
    for path in sorted(paths):
        if not _is_agent_visible_openapi_path(path):
            continue
        path_item = paths[path]
        if not isinstance(path_item, dict):
            continue
        for method in sorted(path_item):
            if method.lower() not in HTTP_METHODS:
                continue
            operation = path_item[method]
            if not isinstance(operation, dict):
                continue
            summary = _bounded_text(operation.get("summary", ""), 160)
            description = _bounded_text(operation.get("description", ""), 600)
            tags = operation.get("tags")
            tag_text = " ".join(str(tag) for tag in tags) if isinstance(tags, list) else ""
            title = f"{method.upper()} {path}" + (f" — {summary}" if summary else "")
            entries.append(
                {
                    "id": f"openapi:{path}#{method.lower()}",
                    "kind": "openapi",
                    "title": title[:MAX_TITLE_CHARS],
                    "text": " ".join([method.upper(), path, summary, description, tag_text]),
                }
            )
    return entries


def _deref(schema: Any, spec: dict[str, Any]) -> Any:
    if not isinstance(schema, dict):
        return schema
    ref = schema.get("$ref")
    if isinstance(ref, str) and ref.startswith("#/components/schemas/"):
        name = ref.rsplit("/", 1)[-1]
        components = spec.get("components")
        schemas = components.get("schemas") if isinstance(components, dict) else None
        target = schemas.get(name) if isinstance(schemas, dict) else None
        if isinstance(target, dict):
            return target
    return schema


def _schema_type(schema: Any, spec: dict[str, Any], depth: int = 0) -> str:
    schema = _deref(schema, spec)
    if not isinstance(schema, dict) or depth > 3:
        return "unknown"
    for key in ("anyOf", "oneOf"):
        variants = schema.get(key)
        if isinstance(variants, list) and variants:
            names = [_schema_type(item, spec, depth + 1) for item in variants]
            return " | ".join(dict.fromkeys(names))
    schema_type = schema.get("type")
    if isinstance(schema_type, list):
        return " | ".join(str(item) for item in schema_type)
    if schema_type == "array":
        return f"array<{_schema_type(schema.get('items'), spec, depth + 1)}>"
    if isinstance(schema_type, str):
        return schema_type
    if isinstance(schema.get("properties"), dict):
        return "object"
    if "enum" in schema:
        return "enum"
    return "unknown"


def _schema_field_line(name: str, field_schema: Any, spec: dict[str, Any], required: bool) -> str:
    resolved = _deref(field_schema, spec)
    if not isinstance(resolved, dict):
        return f"  - {name}: {_schema_type(resolved, spec)}"
    type_name = _schema_type(field_schema, spec)
    parts = [f"  - {name}{' (required)' if required else ''}: {type_name}"]
    enum_values = resolved.get("enum")
    if isinstance(enum_values, list) and enum_values:
        enum_text = ", ".join(str(value) for value in enum_values[:20])
        parts.append(f"enum: {enum_text}")
    if "default" in resolved:
        parts.append(f"default: {_bounded_text(json.dumps(resolved['default']), 60)}")
    return "; ".join(parts)


def _describe_request_schema(schema: Any, spec: dict[str, Any]) -> list[str]:
    resolved = _deref(schema, spec)
    if not isinstance(resolved, dict):
        return ["  (no request schema)"]
    properties = resolved.get("properties")
    if not isinstance(properties, dict) or not properties:
        return [f"  schema: {_schema_type(schema, spec)}"]
    required_names = set(resolved.get("required") or [])
    lines = []
    for name, field_schema in properties.items():
        lines.append(_schema_field_line(str(name), field_schema, spec, str(name) in required_names))
    return lines


def _render_operation(
    path: str,
    method: str,
    operation: dict[str, Any],
    path_item: dict[str, Any],
    spec: dict[str, Any],
) -> str:
    lines = [f"{method.upper()} {path}"]
    summary = _bounded_text(operation.get("summary", ""), 200)
    if summary:
        lines.append(f"Summary: {summary}")
    description = _bounded_text(operation.get("description", ""), 1500)
    if description:
        lines.append(f"Description: {description}")
    parameters = []
    for source in (path_item.get("parameters"), operation.get("parameters")):
        if isinstance(source, list):
            parameters.extend(source)
    if parameters:
        lines.append("Parameters:")
        for parameter in parameters[:25]:
            if not isinstance(parameter, dict):
                continue
            name = str(parameter.get("name", "?"))
            location = str(parameter.get("in", "?"))
            required = ", required" if parameter.get("required") else ""
            desc = _bounded_text(parameter.get("description", ""), 160)
            line = f"  - {name} (in={location}{required})"
            if desc:
                line += f": {desc}"
            lines.append(line)
    request_body = operation.get("requestBody")
    if isinstance(request_body, dict):
        content = request_body.get("content")
        json_content = content.get("application/json") if isinstance(content, dict) else None
        schema = json_content.get("schema") if isinstance(json_content, dict) else None
        if schema is not None:
            lines.append("Request body (application/json):")
            lines.extend(_describe_request_schema(schema, spec))
    responses = operation.get("responses")
    if isinstance(responses, dict):
        codes = ", ".join(sorted(str(code) for code in responses))
        lines.append(f"Responses: {codes}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Bounded output helpers
# ---------------------------------------------------------------------------


def _encode_bounded(payload: dict[str, Any], list_key: str, budget: int) -> str:
    """Serialize JSON, dropping tail list items until it fits the char budget."""
    while True:
        text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        if len(text) <= budget:
            return text
        items = payload.get(list_key)
        if not isinstance(items, list) or not items:
            return text[: max(0, budget - 1)] + "…"
        payload[list_key] = items[:-1]
        payload["truncated"] = True
        payload["returned"] = len(payload[list_key])


def _shrink_value(value: Any, depth: int = 0) -> Any:
    if depth > 4:
        return "…"
    if isinstance(value, str):
        return value if len(value) <= 400 else value[:399] + "…"
    if isinstance(value, list):
        shrunk = [_shrink_value(item, depth + 1) for item in value[:25]]
        if len(value) > 25:
            shrunk.append(f"… (+{len(value) - 25} more)")
        return shrunk
    if isinstance(value, dict):
        items = list(value.items())
        shrunk_dict = {
            str(key): _shrink_value(item, depth + 1) for key, item in items[:60]
        }
        if len(items) > 60:
            shrunk_dict["…"] = f"+{len(items) - 60} more fields"
        return shrunk_dict
    return value


def _encode_shrinkable(payload: dict[str, Any], budget: int) -> str:
    """Serialize JSON under ``budget``: shrink first, then a valid preview envelope."""
    text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    if len(text) <= budget:
        return text
    shrunk = {"truncated": True, **_shrink_value(payload)}
    text = json.dumps(shrunk, ensure_ascii=False, separators=(",", ":"))
    if len(text) <= budget:
        return text
    kept = max(0, budget - 80)
    while kept > 0:
        candidate = json.dumps(
            {"truncated": True, "preview": text[:kept]},
            ensure_ascii=False,
            separators=(",", ":"),
        )
        if len(candidate) <= budget:
            return candidate
        kept -= 50
    return '{"truncated":true}'


# ---------------------------------------------------------------------------
# Tool definitions
# ---------------------------------------------------------------------------


def _estimate_field_schemas() -> dict[str, dict[str, Any]]:
    return {
        "prompt": {"type": "string", "maxLength": 4000, "description": "Generation prompt (optional for an estimate)."},
        "negative_prompt": {"type": "string", "maxLength": 4000},
        "width": {"type": "integer", "minimum": 1, "maximum": 16384},
        "height": {"type": "integer", "minimum": 1, "maximum": 16384},
        "frames": {"type": "integer", "minimum": 1, "maximum": 10000},
        "fps": {"type": "integer", "minimum": 1, "maximum": 240},
        "steps": {"type": "integer", "minimum": 1, "maximum": 200},
        "cfg": {"type": "number", "minimum": 0, "maximum": 30},
        "seed": {"type": "integer", "minimum": -1},
        "resolution": {"type": "string", "maxLength": 40},
        "aspect_ratio": {"type": "string", "maxLength": 20},
        "duration": {"type": "number", "minimum": 0, "maximum": 600},
        "model_variant": {"type": "string", "maxLength": 100},
        "quality_mode": {"type": "string", "maxLength": 40},
        "adapter_hint": {"type": "string", "maxLength": 100, "description": "Force a specific adapter name."},
        "loras": {
            "type": "array",
            "maxItems": 5,
            "description": "Optional LoRA stack ({name, strength}); at most 5 items.",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["name"],
                "properties": {
                    "name": {"type": "string", "minLength": 1, "maxLength": 200},
                    "strength": {"type": "number"},
                },
            },
        },
    }


ESTIMATE_FIELD_ORDER = (
    "operation",
    "target_type",
    "prompt",
    "negative_prompt",
    "width",
    "height",
    "frames",
    "fps",
    "steps",
    "cfg",
    "seed",
    "resolution",
    "aspect_ratio",
    "duration",
    "model_variant",
    "quality_mode",
    "adapter_hint",
    "loras",
)


def tool_definitions() -> list[dict[str, Any]]:
    """Return the MCP ``tools/list`` definitions (small, bounded surface)."""
    estimate_properties: dict[str, Any] = {
        "operation": {
            "type": "string",
            "enum": list(OPERATIONS),
            "description": "Operation to estimate (required).",
        },
        "target_type": {
            "type": "string",
            "enum": list(TARGET_TYPES),
            "description": "Media type the operation produces or consumes (required).",
        },
        **_estimate_field_schemas(),
    }
    return [
        {
            "name": "list_adapters",
            "description": (
                "List registered Oelala V2 adapters as compact rows (name, model_family, "
                "supported_ops, input_types, output_type, compute, lora_format) from the public "
                "GET /v2/adapters endpoint. Filter by operation/output_type/compute; use "
                "get_adapter for full constraints. Read-only."
            ),
            "inputSchema": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "operation": {"type": "string", "enum": list(OPERATIONS)},
                    "output_type": {"type": "string", "enum": list(TARGET_TYPES)},
                    "compute": {"type": "string", "enum": list(COMPUTE_TARGETS)},
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 50,
                        "default": 25,
                        "description": "Maximum adapter rows to return (default 25).",
                    },
                },
            },
        },
        {
            "name": "get_adapter",
            "description": (
                "Get full metadata and constraints for one adapter by name (from GET /v2/adapters). "
                "Read-only; use after list_adapters."
            ),
            "inputSchema": {
                "type": "object",
                "additionalProperties": False,
                "required": ["name"],
                "properties": {
                    "name": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": 100,
                        "description": "Exact adapter name, e.g. from list_adapters.",
                    },
                },
            },
        },
        {
            "name": "estimate",
            "description": (
                "Estimate credit cost and the resolved adapter for a V2 generation request "
                "WITHOUT executing it (public POST /v2/estimate). Never generates, charges or "
                "stores anything. Send operation + target_type and only the optional parameters "
                "you know."
            ),
            "inputSchema": {
                "type": "object",
                "additionalProperties": False,
                "required": ["operation", "target_type"],
                "properties": estimate_properties,
            },
        },
        {
            "name": "get_llms_txt",
            "description": (
                "Fetch the public GET /llms.txt agent index: Oelala's runtime API surfaces, "
                "authentication model and links to machine-readable contracts and docs."
            ),
            "inputSchema": {
                "type": "object",
                "additionalProperties": False,
                "properties": {},
            },
        },
        {
            "name": "search_docs",
            "description": (
                "Search bounded snippets across /llms.txt, the agent-facing part of "
                "/openapi.json (/v2/*, /api/v1/*, /webhooks*, /health*, /llms.txt) and local "
                "repository markdown docs. Progressive disclosure: search first, then call "
                "retrieve_doc with a result id. Read-only."
            ),
            "inputSchema": {
                "type": "object",
                "additionalProperties": False,
                "required": ["query"],
                "properties": {
                    "query": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": 200,
                        "description": "Search terms (e.g. 'estimate credits' or 'adapter').",
                    },
                    "kind": {
                        "type": "string",
                        "enum": ["all", "llms", "openapi", "repo"],
                        "default": "all",
                        "description": "Source filter (default all).",
                    },
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 10,
                        "default": 5,
                        "description": "Maximum results (default 5).",
                    },
                },
            },
        },
        {
            "name": "retrieve_doc",
            "description": (
                "Retrieve bounded content by id from search_docs: 'llms.txt', "
                "'openapi:/v2/estimate#post' (or 'openapi:/v2/estimate'), or 'doc:docs/API_v1.md'. "
                "Use offset/max_chars for continuation. Read-only."
            ),
            "inputSchema": {
                "type": "object",
                "additionalProperties": False,
                "required": ["id"],
                "properties": {
                    "id": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": MAX_SEARCH_OUTPUT_CHARS,
                        "description": "Document id returned by search_docs.",
                    },
                    "max_chars": {
                        "type": "integer",
                        "minimum": MIN_RETRIEVE_CHARS,
                        "maximum": MAX_RETRIEVE_LIMIT_CHARS,
                        "default": MAX_RETRIEVE_DEFAULT_CHARS,
                        "description": "Maximum characters of content (default 4000, cap 8000).",
                    },
                    "offset": {
                        "type": "integer",
                        "minimum": 0,
                        "default": 0,
                        "description": "Character offset for continuation.",
                    },
                },
            },
        },
    ]


TOOL_SCHEMAS: dict[str, dict[str, Any]] = {
    definition["name"]: definition["inputSchema"] for definition in tool_definitions()
}


# ---------------------------------------------------------------------------
# Minimal JSON Schema validator for the tool arguments above
# ---------------------------------------------------------------------------


def _check_enum(value: Any, schema: dict[str, Any], path: str, errors: list[str]) -> None:
    enum_values = schema.get("enum")
    if isinstance(enum_values, list) and value not in enum_values:
        allowed = ", ".join(str(item) for item in enum_values)
        errors.append(f"{path}: must be one of [{allowed}]")


def validate_arguments(value: Any, schema: dict[str, Any], path: str = "$") -> list[str]:
    """Validate the JSON-Schema subset used by this server's input schemas."""
    errors: list[str] = []
    if not isinstance(schema, dict):
        return errors
    expected = schema.get("type")
    if expected == "object":
        if not isinstance(value, dict):
            return [f"{path}: expected object"]
        properties = schema.get("properties")
        properties = properties if isinstance(properties, dict) else {}
        required = schema.get("required")
        if isinstance(required, list):
            for name in required:
                if name not in value:
                    errors.append(f"{path}.{name}: missing required field")
        if schema.get("additionalProperties") is False:
            for name in value:
                if name not in properties:
                    errors.append(f"{path}.{name}: unexpected field")
        for name, item in value.items():
            if name in properties:
                errors.extend(validate_arguments(item, properties[name], f"{path}.{name}"))
        return errors
    if expected == "array":
        if not isinstance(value, list):
            return [f"{path}: expected array"]
        max_items = schema.get("maxItems")
        if isinstance(max_items, int) and len(value) > max_items:
            errors.append(f"{path}: at most {max_items} items")
        item_schema = schema.get("items", {})
        for index, item in enumerate(value):
            errors.extend(validate_arguments(item, item_schema, f"{path}[{index}]"))
        return errors
    if expected == "string":
        if not isinstance(value, str):
            return [f"{path}: expected string"]
        min_length = schema.get("minLength")
        if isinstance(min_length, int) and len(value) < min_length:
            errors.append(f"{path}: at least {min_length} characters")
        max_length = schema.get("maxLength")
        if isinstance(max_length, int) and len(value) > max_length:
            errors.append(f"{path}: at most {max_length} characters")
    elif expected == "integer":
        if isinstance(value, bool) or not isinstance(value, int):
            return [f"{path}: expected integer"]
        _check_number_bounds(value, schema, path, errors)
    elif expected == "number":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return [f"{path}: expected number"]
        if not math.isfinite(value):
            return [f"{path}: expected a finite number"]
        _check_number_bounds(value, schema, path, errors)
    elif expected == "boolean":
        if not isinstance(value, bool):
            return [f"{path}: expected boolean"]
    _check_enum(value, schema, path, errors)
    return errors


def _check_number_bounds(
    value: int | float, schema: dict[str, Any], path: str, errors: list[str]
) -> None:
    minimum = schema.get("minimum")
    if isinstance(minimum, (int, float)) and value < minimum:
        errors.append(f"{path}: must be >= {minimum}")
    maximum = schema.get("maximum")
    if isinstance(maximum, (int, float)) and value > maximum:
        errors.append(f"{path}: must be <= {maximum}")


# ---------------------------------------------------------------------------
# Server
# ---------------------------------------------------------------------------


def _has_symlink_component(root: Path, path: Path) -> bool:
    try:
        relative = path.relative_to(root)
    except ValueError:
        return True
    current = root
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            return True
    return False


def _repo_doc_relpaths(root: Path) -> list[str]:
    """Allowlisted repository markdown docs relative to the docs root.

    Symlinks anywhere in the path are skipped so a link under ``docs/`` cannot
    pull an arbitrary file into the searchable set.
    """
    try:
        resolved_root = root.resolve()
    except OSError:
        return []
    candidates: set[Path] = set()
    for pattern in ("docs/**/*.md", "sdk/**/*.md"):
        try:
            candidates.update(path for path in root.glob(pattern) if path.is_file())
        except OSError:
            continue
    for relative in ("README.md", "mcp-server/README.md"):
        path = root / relative
        if path.is_file():
            candidates.add(path)
    relatives: list[str] = []
    for path in candidates:
        try:
            if _has_symlink_component(root, path):
                continue
            resolved = path.resolve()
            resolved.relative_to(resolved_root)
            if resolved.stat().st_size > MAX_REPO_DOC_BYTES:
                continue
            relative = path.relative_to(root).as_posix()
        except (OSError, ValueError):
            continue
        if relative not in relatives:
            relatives.append(relative)
    return sorted(relatives)


class OelalaMcpServer:
    """MCP JSON-RPC dispatcher and read-only discovery tools."""

    def __init__(
        self,
        config: Config | None = None,
        *,
        transport: httpx.BaseTransport | None = None,
        client: DiscoveryClient | None = None,
    ) -> None:
        self.config = config or Config.from_env()
        self.client = client or DiscoveryClient(self.config, transport=transport)
        self._repo_entries_cache: list[dict[str, str]] | None = None

    def close(self) -> None:
        self.client.close()

    # -- JSON-RPC ---------------------------------------------------------

    def handle_message(self, message: Any) -> dict[str, Any] | None:
        """Handle one decoded JSON-RPC message; return a response or None."""
        if not isinstance(message, dict):
            return _error_response(None, -32600, "Invalid Request: expected a JSON object")
        has_id = "id" in message
        message_id = message.get("id")
        # JSON-RPC identifiers are strings, numbers or null.  bool is an int subclass in
        # Python but not a JSON number, and NaN/Infinity are not valid JSON numbers.
        if has_id and (
            isinstance(message_id, bool)
            or not isinstance(message_id, (str, int, float, type(None)))
            or (isinstance(message_id, float) and not math.isfinite(message_id))
        ):
            return _error_response(None, -32600, "Invalid Request: invalid id")
        if message.get("jsonrpc") != "2.0" or not isinstance(message.get("method"), str):
            # Not a valid Request object, so it is not a valid notification either:
            # JSON-RPC requires an Invalid Request error (null id when no id was sent).
            return _error_response(message_id if has_id else None, -32600, "Invalid Request")
        method = message["method"]
        params = message.get("params")
        if params is None:
            params = {}
        if not isinstance(params, dict):
            if not has_id:
                return None
            return _error_response(message_id, -32602, "Invalid params: expected an object")
        if not has_id:
            # Notifications (for example notifications/initialized) need no response.
            if method == "notifications/initialized":
                logger.info("🔍 client initialized")
            return None
        try:
            if method == "initialize":
                result: Any = self._initialize(params)
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": tool_definitions()}
            elif method == "tools/call":
                result = self._tools_call(params)
            else:
                return _error_response(message_id, -32601, f"Method not found: {method}")
        except JsonRpcError as exc:
            return _error_response(message_id, exc.code, exc.message)
        except Exception:  # pragma: no cover - defensive last resort
            logger.exception("❌ internal error while handling %s", method)
            return _error_response(message_id, -32603, "Internal error")
        return {"jsonrpc": "2.0", "id": message_id, "result": result}

    def _initialize(self, params: dict[str, Any]) -> dict[str, Any]:
        requested = params.get("protocolVersion")
        version = (
            requested if requested in SUPPORTED_PROTOCOL_VERSIONS else DEFAULT_PROTOCOL_VERSION
        )
        client_info = params.get("clientInfo")
        if isinstance(client_info, dict):
            logger.info(
                "🔍 initialize from %s %s",
                client_info.get("name", "unknown"),
                client_info.get("version", ""),
            )
        return {
            "protocolVersion": version,
            "capabilities": {"tools": {}},
            "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
            "instructions": INSTRUCTIONS,
        }

    def _tools_call(self, params: dict[str, Any]) -> dict[str, Any]:
        name = params.get("name")
        if not isinstance(name, str) or not name:
            raise JsonRpcError(-32602, "Invalid params: 'name' must be a tool name")
        if name not in TOOL_SCHEMAS:
            raise JsonRpcError(-32602, f"Unknown tool: {name}")
        arguments = params.get("arguments")
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, dict):
            raise JsonRpcError(-32602, "Invalid params: 'arguments' must be an object")
        errors = validate_arguments(arguments, TOOL_SCHEMAS[name])
        if errors:
            raise JsonRpcError(
                -32602,
                f"Invalid arguments for {name}: " + "; ".join(errors[:5]),
            )
        handler = getattr(self, f"_tool_{name}")
        logger.info("🔍 tools/call %s", name)
        try:
            text = handler(arguments)
        except DiscoveryError as exc:
            return {"content": [{"type": "text", "text": str(exc)}], "isError": True}
        return {"content": [{"type": "text", "text": text}]}

    # -- Tools ------------------------------------------------------------

    def _tool_list_adapters(self, arguments: dict[str, Any]) -> str:
        data = self.client.get_adapters()
        adapters = [item for item in data["adapters"] if isinstance(item, dict)]
        operation = arguments.get("operation")
        output_type = arguments.get("output_type")
        compute = arguments.get("compute")
        rows: list[dict[str, Any]] = []
        for adapter in adapters:
            if operation and operation not in (adapter.get("supported_ops") or []):
                continue
            if output_type and adapter.get("output_type") != output_type:
                continue
            if compute and adapter.get("compute") != compute:
                continue
            rows.append(
                {
                    key: adapter.get(key)
                    for key in (
                        "name",
                        "model_family",
                        "supported_ops",
                        "input_types",
                        "output_type",
                        "compute",
                        "lora_format",
                    )
                }
            )
        rows.sort(key=lambda row: str(row.get("name") or ""))
        total = len(rows)
        limit = arguments.get("limit", 25)
        selected = rows[:limit]
        count = data.get("count")
        payload: dict[str, Any] = {
            "count": count if isinstance(count, int) else len(adapters),
            "matched": total,
            "returned": len(selected),
            "truncated": total > limit,
            "filters": {
                key: value
                for key, value in (
                    ("operation", operation),
                    ("output_type", output_type),
                    ("compute", compute),
                )
                if value
            },
            "adapters": selected,
            "hint": "Use get_adapter(name=...) for full constraints; use estimate for credit cost.",
        }
        return _encode_bounded(payload, "adapters", MAX_LIST_OUTPUT_CHARS)

    def _tool_get_adapter(self, arguments: dict[str, Any]) -> str:
        name = arguments["name"]
        adapters = [
            item for item in self.client.get_adapters()["adapters"] if isinstance(item, dict)
        ]
        for adapter in adapters:
            if adapter.get("name") == name:
                payload = {
                    "adapter": adapter,
                    "source": "GET /v2/adapters (public, read-only)",
                }
                return _encode_shrinkable(payload, MAX_ADAPTER_OUTPUT_CHARS)
        names = [str(adapter.get("name")) for adapter in adapters if adapter.get("name")]
        available = ", ".join(names[:30]) or "(none)"
        raise DiscoveryError(
            f"Unknown adapter {name!r}. Available adapters: {available}. "
            "Use list_adapters to filter or get the exact name."
        )

    def _tool_estimate(self, arguments: dict[str, Any]) -> str:
        body = {
            field: arguments[field]
            for field in ESTIMATE_FIELD_ORDER
            if field in arguments
        }
        result = self.client.estimate(body)
        payload = {
            "request": body,
            "result": result,
            "note": "Estimate only: nothing was generated and no credits were charged.",
        }
        return _encode_shrinkable(payload, MAX_ESTIMATE_OUTPUT_CHARS)

    def _tool_get_llms_txt(self, arguments: dict[str, Any]) -> str:
        text = self.client.get_llms_txt()
        if len(text) > MAX_LLMS_OUTPUT_CHARS:
            return text[:MAX_LLMS_OUTPUT_CHARS] + "\n\n[truncated at 8000 characters]"
        return text

    def _repo_entries(self) -> list[dict[str, str]]:
        if self._repo_entries_cache is not None:
            return self._repo_entries_cache
        entries: list[dict[str, str]] = []
        root = self.config.docs_root
        if root is not None and root.is_dir():
            for relative in _repo_doc_relpaths(root):
                try:
                    text = (root / relative).read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                entries.extend(
                    _split_markdown(f"doc:{relative}", "repo", relative, text)
                )
        self._repo_entries_cache = entries
        return entries

    def _llms_entries(self) -> list[dict[str, str]]:
        return _split_markdown("llms.txt", "llms", "llms.txt", self.client.get_llms_txt())

    def _tool_search_docs(self, arguments: dict[str, Any]) -> str:
        query = arguments["query"].strip()
        kind = arguments.get("kind", "all")
        limit = arguments.get("limit", 5)
        tokens = _query_tokens(query)
        if not tokens:
            return json.dumps(
                {
                    "query": query,
                    "kind": kind,
                    "results": [],
                    "total_matches": 0,
                    "note": "Query contains no searchable terms (use letters or digits).",
                },
                ensure_ascii=False,
                separators=(",", ":"),
            )
        entries: list[dict[str, str]] = []
        warnings: list[str] = []
        if kind in ("all", "repo"):
            entries.extend(self._repo_entries())
        if kind in ("all", "llms"):
            try:
                entries.extend(self._llms_entries())
            except DiscoveryError as exc:
                if kind == "llms":
                    raise
                warnings.append(str(exc))
        if kind in ("all", "openapi"):
            try:
                entries.extend(_openapi_entries(self.client.get_openapi()))
            except DiscoveryError as exc:
                if kind == "openapi":
                    raise
                warnings.append(str(exc))
        if not entries:
            if warnings:
                raise DiscoveryError(
                    "Docs search could not load any source: " + " | ".join(warnings)
                )
            if kind == "repo":
                return json.dumps(
                    {
                        "query": query,
                        "kind": kind,
                        "results": [],
                        "total_matches": 0,
                        "note": (
                            "Repository docs are not available in this checkout; set "
                            f"{DOCS_ROOT_ENV} to a repository root containing docs/."
                        ),
                    },
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
            raise DiscoveryError("No documentation sources were available to search.")
        scored: list[tuple[float, float, dict[str, str], str]] = []
        for entry in entries:
            coverage, score = _score_entry(tokens, entry)
            if score <= 0:
                continue
            scored.append((coverage, score, entry, _snippet(tokens, entry)))
        scored.sort(key=lambda item: (-item[0], -item[1], item[2]["id"], item[2]["title"]))
        total_matches = len(scored)
        results = []
        for _coverage, _score, entry, snippet in scored[:limit]:
            results.append(
                {
                    "id": entry["id"],
                    "kind": entry["kind"],
                    "title": entry["title"][:MAX_TITLE_CHARS],
                    "snippet": snippet[:MAX_SNIPPET_CHARS],
                }
            )
        payload: dict[str, Any] = {
            "query": query,
            "kind": kind,
            "results": results,
            "total_matches": total_matches,
            "returned": len(results),
            "truncated": total_matches > len(results),
        }
        if warnings:
            payload["warnings"] = warnings[:3]
        return _encode_bounded(payload, "results", MAX_SEARCH_OUTPUT_CHARS)

    def _read_repo_doc(self, relative: str) -> str:
        root = self.config.docs_root
        if root is None or not root.is_dir():
            raise DiscoveryError(
                "Repository docs are not available here; set "
                f"{DOCS_ROOT_ENV} to a repository root containing docs/."
            )
        candidate = PurePosixPath(relative)
        if (
            not relative
            or relative.startswith("/")
            or "\\" in relative
            or any(part in ("", ".", "..") for part in candidate.parts)
        ):
            raise DiscoveryError(f"Invalid document id path: {relative!r}")
        allowed = set(_repo_doc_relpaths(root))
        if relative not in allowed:
            raise DiscoveryError(
                f"Repository document is not in the docs index: {relative!r}. "
                "Use search_docs (kind='repo') to find an available doc id."
            )
        path = root / relative
        if path.is_symlink():
            raise DiscoveryError(f"Repository document is not in the docs index: {relative!r}")
        try:
            resolved = path.resolve()
            resolved.relative_to(root.resolve())
            return resolved.read_text(encoding="utf-8", errors="replace")
        except (OSError, ValueError):
            raise DiscoveryError(f"Could not read repository document: {relative!r}") from None

    def _render_openapi_doc(self, document_id: str) -> str:
        target = document_id[len("openapi:") :].strip()
        path, _separator, method = target.partition("#")
        if not path.startswith("/") or not _is_agent_visible_openapi_path(path):
            raise DiscoveryError(
                f"{document_id!r} is not part of the agent-facing OpenAPI surface "
                "(/v2/*, /api/v1/*, /webhooks*, /health*, /llms.txt). "
                "Use search_docs with kind='openapi' to find available operations."
            )
        spec = self.client.get_openapi()
        paths = spec.get("paths")
        path_item = paths.get(path) if isinstance(paths, dict) else None
        if not isinstance(path_item, dict):
            raise DiscoveryError(f"OpenAPI path not found: {path}")
        methods = [
            name
            for name in sorted(path_item)
            if name.lower() in HTTP_METHODS and isinstance(path_item[name], dict)
        ]
        if method:
            method = method.lower()
            if method not in methods:
                raise DiscoveryError(
                    f"OpenAPI operation not found: {method.upper()} {path}. "
                    f"Available methods: {', '.join(item.upper() for item in methods) or '(none)'}."
                )
            selected = [method]
        else:
            selected = methods
        if not selected:
            raise DiscoveryError(f"OpenAPI path has no documentable operations: {path}")
        return "\n\n".join(
            _render_operation(path, name, path_item[name], path_item, spec)
            for name in selected
        )

    def _tool_retrieve_doc(self, arguments: dict[str, Any]) -> str:
        document_id = arguments["id"].strip()
        max_chars = arguments.get("max_chars", MAX_RETRIEVE_DEFAULT_CHARS)
        offset = arguments.get("offset", 0)
        if document_id == "llms.txt":
            kind = "llms"
            content = self.client.get_llms_txt()
        elif document_id.startswith("openapi:"):
            kind = "openapi"
            content = self._render_openapi_doc(document_id)
        elif document_id.startswith("doc:"):
            kind = "repo"
            content = self._read_repo_doc(document_id[len("doc:") :])
        else:
            raise DiscoveryError(
                f"Unknown document id {document_id!r}. Use search_docs to find ids; supported "
                "forms are 'llms.txt', 'doc:<repo-path>' and 'openapi:<path>#<method>'."
            )
        total = len(content)
        if offset >= total:
            chunk = ""
            next_offset = None
        else:
            chunk = content[offset : offset + max_chars]
            next_offset = offset + len(chunk) if offset + max_chars < total else None
        payload = {
            "id": document_id,
            "kind": kind,
            "content": chunk,
            "offset": offset,
            "next_offset": next_offset,
            "truncated": next_offset is not None,
            "total_chars": total,
        }
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


# ---------------------------------------------------------------------------
# stdio transport
# ---------------------------------------------------------------------------


def _error_response(message_id: Any, code: int, message: str) -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": message_id,
        "error": {"code": code, "message": message},
    }


def _discard(stream: BinaryIO, length: int) -> None:
    remaining = length
    while remaining > 0:
        chunk = stream.read(min(remaining, 65536))
        if not chunk:
            return
        remaining -= len(chunk)


def _read_line(stream: BinaryIO, limit: int) -> bytes | None:
    """Read one bounded line; oversized lines are drained and returned as ``b"!"``.

    ``b"!"`` is invalid JSON, so the caller answers with a parse error and the
    stream stays aligned at the next newline for the following request.
    """
    line = stream.readline(limit + 1)
    if not line:
        return None
    if len(line) > limit:
        while line and not line.endswith(b"\n"):
            line = stream.readline(65536)
        return b"!"
    return line


def _read_frame(stream: BinaryIO) -> bytes | None:
    """Read one bounded JSON-RPC frame: newline JSON, Content-Length tolerated."""
    while True:
        line = _read_line(stream, MAX_FRAME_BYTES)
        if line is None:
            return None
        if line == b"!":
            return line
        if line in (b"\n", b"\r\n"):
            continue
        break
    if line.lower().startswith(b"content-length:"):
        try:
            length = int(line.split(b":", 1)[1].strip())
        except (IndexError, ValueError):
            return line.strip()
        while True:
            header = _read_line(stream, MAX_HEADER_BYTES)
            if header is None:
                return None
            if header == b"!":
                return b"!"
            if header in (b"\n", b"\r\n"):
                break
        if length < 0:
            return b"!"
        if length > MAX_FRAME_BYTES:
            _discard(stream, length)
            return b"!"
        body = stream.read(length)
        return body if len(body) == length else None
    return line.strip()


def _write_response(stream: BinaryIO, response: dict[str, Any]) -> None:
    # Escape non-ASCII so a client-supplied unpaired surrogate (for example in an
    # echoed ``id``) cannot raise UnicodeEncodeError when encoding the frame.
    data = json.dumps(response, ensure_ascii=True, separators=(",", ":")) + "\n"
    stream.write(data.encode("utf-8"))
    stream.flush()


def _configure_logging() -> None:
    level_name = os.environ.get(LOG_LEVEL_ENV, "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)
    logging.basicConfig(
        stream=sys.stderr,
        level=level,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )


def serve_stdio(
    server: OelalaMcpServer,
    stdin: BinaryIO | None = None,
    stdout: BinaryIO | None = None,
) -> int:
    """Run the newline-delimited JSON-RPC loop until stdin closes."""
    input_stream = stdin if stdin is not None else sys.stdin.buffer
    output_stream = stdout if stdout is not None else sys.stdout.buffer
    while True:
        raw = _read_frame(input_stream)
        if raw is None:
            break
        if not raw.strip():
            continue
        try:
            message = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError, RecursionError):
            # JSONDecodeError is a ValueError; Python 3.11+ also raises ValueError for
            # integer literals above the digit limit and RecursionError for deep nesting.
            _write_response(
                output_stream, _error_response(None, -32700, "Parse error: invalid JSON")
            )
            continue
        response = server.handle_message(message)
        if response is not None:
            _write_response(output_stream, response)
    return 0


def main(argv: list[str] | None = None) -> int:
    del argv  # no command line options; configuration comes from the environment
    _configure_logging()
    try:
        config = Config.from_env()
    except ConfigError as exc:
        logger.error("❌ configuration error: %s", exc)
        print(f"{SERVER_NAME}: configuration error: {exc}", file=sys.stderr)
        return 2
    try:
        server = OelalaMcpServer(config)
    except Exception as exc:  # pragma: no cover - defensive startup guard
        logger.error("❌ failed to start %s: %s", SERVER_NAME, exc)
        return 2
    logger.info(
        "🔍 %s %s started (base_url=%s, docs_root=%s)",
        SERVER_NAME,
        SERVER_VERSION,
        config.base_url,
        config.docs_root,
    )
    try:
        return serve_stdio(server)
    except BrokenPipeError:
        return 0
    finally:
        server.close()


if __name__ == "__main__":
    raise SystemExit(main())
