"""Unit tests for the read-only Oelala MCP server (``mcp-server/``).

No network is used: HTTP is served through an ``httpx.MockTransport`` stub and
repository docs come from a temporary directory.  The stdio subprocess tests
only exercise handshake/list/ping, which never makes an HTTP request.
"""

from __future__ import annotations

import importlib.util
import io
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SERVER_PATH = REPO_ROOT / "mcp-server" / "oelala_mcp" / "server.py"
MCP_DIR = REPO_ROOT / "mcp-server"

REAL_OPERATIONS = [
    "generate",
    "transform",
    "edit",
    "upscale",
    "interpolate",
    "swap",
    "caption",
    "lipsync",
    "inpaint",
]
REAL_TARGET_TYPES = ["image", "video", "audio", "text"]
EXPECTED_TOOL_NAMES = {
    "list_adapters",
    "get_adapter",
    "estimate",
    "get_llms_txt",
    "search_docs",
    "retrieve_doc",
}

SAMPLE_ADAPTERS = [
    {
        "name": "demo-image-t2i",
        "model_family": "flux",
        "supported_ops": ["generate"],
        "input_types": ["text"],
        "output_type": "image",
        "compute": "local",
        "lora_format": "single",
        "constraints": {"max_width": 2048, "max_height": 2048, "default_steps": 20},
    },
    {
        "name": "demo-video-i2v",
        "model_family": "ltx",
        "supported_ops": ["generate", "transform"],
        "input_types": ["image"],
        "output_type": "video",
        "compute": "cloud",
        "lora_format": "single",
        "constraints": {"max_width": 1280, "max_height": 768, "max_frames": 257},
    },
    {
        "name": "demo-caption",
        "model_family": "qwen",
        "supported_ops": ["caption"],
        "input_types": ["image"],
        "output_type": "text",
        "compute": "local",
        "lora_format": "none",
        "constraints": {"default_steps": 1},
    },
]

SAMPLE_LLMS_TXT = """# Oelala

## Runtime API surfaces (current state)

- `GET /v2/adapters` — list registered adapters; public.
- `POST /v2/estimate` — estimate credit cost without executing; credits are not charged.

## Machine-readable contract and docs

- OpenAPI spec: sdk/openapi.json
- API v1 guide: docs/API_v1.md
"""

SAMPLE_OPENAPI = {
    "openapi": "3.1.0",
    "paths": {
        "/v2/adapters": {
            "get": {
                "summary": "List adapters",
                "description": "List registered adapters with constraints. Public.",
                "tags": ["v2-generation"],
                "responses": {"200": {"description": "ok"}},
            }
        },
        "/v2/estimate": {
            "post": {
                "summary": "Estimate credit cost",
                "description": (
                    "Estimate credit cost for a GenerationRequest without executing it; "
                    "credits are not charged."
                ),
                "tags": ["v2-generation"],
                "parameters": [
                    {
                        "name": "X-Request-ID",
                        "in": "header",
                        "required": False,
                        "description": "Optional request correlation id",
                    }
                ],
                "requestBody": {
                    "required": True,
                    "content": {
                        "application/json": {
                            "schema": {"$ref": "#/components/schemas/GenerationRequest"}
                        }
                    },
                },
                "responses": {
                    "200": {"description": "ok"},
                    "422": {"description": "Validation error"},
                },
            }
        },
        "/health": {
            "get": {
                "summary": "Health",
                "description": "Liveness health check.",
                "responses": {"200": {"description": "ok"}},
            }
        },
        "/webhooks": {
            "get": {
                "summary": "List webhooks",
                "description": "List webhook subscriptions.",
                "responses": {"200": {"description": "ok"}},
            }
        },
        "/comfyui/queue": {
            "get": {
                "summary": "Raw ComfyUI queue",
                "description": "Internal comfyui queue proxy.",
                "responses": {"200": {"description": "ok"}},
            }
        },
        "/api/admin/users": {
            "get": {
                "summary": "Admin users",
                "description": "Admin user list.",
                "responses": {"200": {"description": "ok"}},
            }
        },
    },
    "components": {
        "schemas": {
            "GenerationRequest": {
                "type": "object",
                "required": ["operation", "target_type"],
                "properties": {
                    "operation": {"type": "string", "enum": REAL_OPERATIONS},
                    "target_type": {"type": "string", "enum": REAL_TARGET_TYPES},
                    "prompt": {"type": "string", "default": ""},
                    "width": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
                },
            }
        }
    },
}

GUIDE_TEXT = (
    "# Developer guide\n\n"
    "## Estimating credits\n\n"
    "Use the estimate tool for a credit estimate; the unique_word_501 marker lives here. "
    "This paragraph is deliberately long so bounded retrieval has several chunks to walk. "
    + ("Padding about adapters and estimates keeps the section long. " * 6)
    + "\n\n## Webhooks for humans\n\n"
    "A webhook signature is described in detail. "
    "The docs mention the webhook secret verification flow and event delivery.\n"
)


def _load_server_module():
    name = "oelala_mcp_server"
    existing = sys.modules.get(name)
    if existing is not None:
        return existing
    spec = importlib.util.spec_from_file_location(name, SERVER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # Register before exec so ``dataclasses`` can resolve ``sys.modules[__module__]``.
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def mcp():
    return _load_server_module()


@pytest.fixture
def docs_root(tmp_path):
    root = tmp_path / "checkout"
    (root / "docs" / "nested").mkdir(parents=True)
    (root / "sdk").mkdir()
    (root / "mcp-server").mkdir()
    (root / "docs" / "guide.md").write_text(GUIDE_TEXT, encoding="utf-8")
    (root / "docs" / "nested" / "deep.md").write_text(
        "# Deep dive\n\nAdapters across nested docs mention unique_word_501 and guidance.\n",
        encoding="utf-8",
    )
    (root / "sdk" / "README.md").write_text(
        "# SDK docs\n\n## Credits\n\nThe SDK docs mention estimate credits and adapter names.\n",
        encoding="utf-8",
    )
    (root / "README.md").write_text(
        "# Repository\n\nTop-level README mentions unique_word_501 and docs search.\n",
        encoding="utf-8",
    )
    (root / "mcp-server" / "README.md").write_text(
        "# MCP server\n\nMCP docs for doc search tests mention adapters.\n",
        encoding="utf-8",
    )
    (root / "secret.md").write_text(
        "TOP_SECRET_MARKER should never be indexed or retrievable.\n", encoding="utf-8"
    )
    return root


class FakeOelalaApi:
    """MockTransport callable with default routes and optional per-test override."""

    def __init__(self, handler=None):
        self._handler = handler
        self.requests: list[httpx.Request] = []
        self.counts: dict[str, int] = {}

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        route = f"{request.method} {request.url.path}"
        self.counts[route] = self.counts.get(route, 0) + 1
        if self._handler is not None:
            response = self._handler(request)
            if response is not None:
                return response
        return self._default(request)

    @staticmethod
    def _default(request: httpx.Request) -> httpx.Response:
        route = (request.method, request.url.path)
        if route == ("GET", "/v2/adapters"):
            return httpx.Response(
                200,
                json={"adapters": SAMPLE_ADAPTERS, "count": len(SAMPLE_ADAPTERS)},
                request=request,
            )
        if route == ("GET", "/llms.txt"):
            return httpx.Response(200, text=SAMPLE_LLMS_TXT, request=request)
        if route == ("GET", "/openapi.json"):
            return httpx.Response(200, json=SAMPLE_OPENAPI, request=request)
        if route == ("POST", "/v2/estimate"):
            body = json.loads(request.content or b"{}")
            if body.get("operation") not in REAL_OPERATIONS:
                return httpx.Response(
                    422,
                    json={
                        "detail": [
                            {
                                "loc": ["body", "operation"],
                                "msg": "Input should be a valid operation",
                                "type": "enum",
                            }
                        ]
                    },
                    request=request,
                )
            return httpx.Response(
                200,
                json={
                    "adapter": "demo-image-t2i",
                    "credits_required": 7,
                    "constraints": {"max_width": 2048},
                },
                request=request,
            )
        return httpx.Response(
            404, json={"detail": f"no route for {request.url.path}"}, request=request
        )


class GuardedStream(httpx.SyncByteStream):
    """Stream that records how many chunks were pulled and whether it was closed."""

    def __init__(self, chunks: list[bytes]):
        self.chunks = chunks
        self.yielded = 0
        self.closed = False

    def __iter__(self):
        for chunk in self.chunks:
            self.yielded += 1
            yield chunk

    def close(self) -> None:
        self.closed = True


@pytest.fixture
def make_server(mcp, docs_root):
    servers = []

    def _make(
        handler=None,
        *,
        timeout=2.5,
        base_url="http://api.test.invalid",
        docs_root_value=docs_root,
        docs_root_set=True,
    ):
        fake = FakeOelalaApi(handler)
        kwargs = {"base_url": base_url, "timeout_seconds": timeout}
        if docs_root_set:
            kwargs["docs_root"] = docs_root_value
        config = mcp.Config(**kwargs)
        server = mcp.OelalaMcpServer(config, transport=httpx.MockTransport(fake))
        servers.append(server)
        return SimpleNamespace(server=server, fake=fake)

    yield _make
    for server in servers:
        server.close()


def call_tool(harness, name, arguments=None):
    response = harness.server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments if arguments is not None else {}},
        }
    )
    assert "error" not in response, response
    result = response["result"]
    assert result["content"][0]["type"] == "text"
    return result


def tool_result_text(result):
    return result["content"][0]["text"]


# ---------------------------------------------------------------------------
# Tool list, schema and protocol
# ---------------------------------------------------------------------------


def test_tools_list_exposes_small_read_only_surface(make_server, mcp):
    harness = make_server()
    response = harness.server.handle_message({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    tools = response["result"]["tools"]
    names = [tool["name"] for tool in tools]
    assert set(names) == EXPECTED_TOOL_NAMES
    assert len(names) == len(EXPECTED_TOOL_NAMES)
    assert len(tools) <= 8
    by_name = {tool["name"]: tool for tool in tools}
    for name, tool in by_name.items():
        assert tool["description"]
        schema = tool["inputSchema"]
        assert schema["type"] == "object"
        assert schema["additionalProperties"] is False
        json.dumps(schema)
        for forbidden in ("generate", "upload", "webhook", "billing", "comfy", "create", "write"):
            assert forbidden not in name
    estimate_schema = by_name["estimate"]["inputSchema"]
    assert estimate_schema["required"] == ["operation", "target_type"]
    assert estimate_schema["properties"]["operation"]["enum"] == REAL_OPERATIONS
    assert estimate_schema["properties"]["target_type"]["enum"] == REAL_TARGET_TYPES
    assert by_name["get_adapter"]["inputSchema"]["required"] == ["name"]
    assert by_name["search_docs"]["inputSchema"]["required"] == ["query"]
    assert by_name["retrieve_doc"]["inputSchema"]["required"] == ["id"]
    assert by_name["list_adapters"]["inputSchema"]["properties"]["operation"]["enum"] == (
        REAL_OPERATIONS
    )
    serialized = json.dumps(tools) + mcp.INSTRUCTIONS
    assert "/v2/generate" not in serialized
    assert "/v2/adapters" in serialized
    assert "POST /v2/estimate" in serialized


def test_initialize_protocol_negotiation_and_server_info(make_server, mcp):
    harness = make_server()
    for requested in mcp.SUPPORTED_PROTOCOL_VERSIONS:
        response = harness.server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": requested,
                    "clientInfo": {"name": "test-client", "version": "1.0"},
                },
            }
        )
        result = response["result"]
        assert result["protocolVersion"] == requested
        assert result["serverInfo"] == {"name": mcp.SERVER_NAME, "version": mcp.SERVER_VERSION}
        assert "tools" in result["capabilities"]
        assert "read-only" in result["instructions"].lower()
        assert "API keys" in result["instructions"]
    unknown = harness.server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "initialize",
            "params": {"protocolVersion": "1999-01-01"},
        }
    )
    assert unknown["result"]["protocolVersion"] == mcp.SUPPORTED_PROTOCOL_VERSIONS[0]
    empty = harness.server.handle_message(
        {"jsonrpc": "2.0", "id": 3, "method": "initialize", "params": {}}
    )
    assert empty["result"]["protocolVersion"] == mcp.DEFAULT_PROTOCOL_VERSION


def test_initialize_declines_batch_protocol_revisions(make_server, mcp):
    # The older MCP revisions require JSON-RPC batching; advertising only the current
    # non-batching revision keeps negotiation and dispatch behavior consistent.
    assert mcp.SUPPORTED_PROTOCOL_VERSIONS == ("2025-06-18",)
    assert mcp.DEFAULT_PROTOCOL_VERSION == "2025-06-18"
    harness = make_server()
    for legacy in ("2025-03-26", "2024-11-05"):
        response = harness.server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": legacy},
            }
        )
        assert response["result"]["protocolVersion"] == "2025-06-18"
    batch = [
        {"jsonrpc": "2.0", "id": "a", "method": "ping"},
        {"jsonrpc": "2.0", "id": "b", "method": "ping"},
    ]
    response = harness.server.handle_message(batch)
    assert response["id"] is None
    assert response["error"]["code"] == -32600


def test_protocol_errors_and_notifications(make_server):
    harness = make_server()
    server = harness.server
    assert server.handle_message({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    assert server.handle_message({"jsonrpc": "2.0", "method": "unknown/notification"}) is None
    assert server.handle_message({"jsonrpc": "2.0", "id": 0, "method": "ping"}) == {
        "jsonrpc": "2.0",
        "id": 0,
        "result": {},
    }
    cases = [
        ([], -32600),
        ("hello", -32600),
        ({}, -32600),
        ({"jsonrpc": "1.0", "method": "ping"}, -32600),
        ({"jsonrpc": "2.0"}, -32600),
        ({"jsonrpc": "1.0", "id": 1, "method": "ping"}, -32600),
        ({"jsonrpc": "2.0", "id": 2, "method": "missing/method"}, -32601),
        (
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "nope"}},
            -32602,
        ),
        (
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "list_adapters", "arguments": []},
            },
            -32602,
        ),
        (
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {"name": "estimate", "arguments": {"operation": "generate"}},
            },
            -32602,
        ),
        (
            {
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {
                    "name": "estimate",
                    "arguments": {"operation": "bogus", "target_type": "image"},
                },
            },
            -32602,
        ),
        (
            {
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": {
                    "name": "estimate",
                    "arguments": {"operation": 5, "target_type": "image"},
                },
            },
            -32602,
        ),
        (
            {
                "jsonrpc": "2.0",
                "id": 8,
                "method": "tools/call",
                "params": {
                    "name": "estimate",
                    "arguments": {
                        "operation": "generate",
                        "target_type": "image",
                        "width": True,
                    },
                },
            },
            -32602,
        ),
        (
            {
                "jsonrpc": "2.0",
                "id": 9,
                "method": "tools/call",
                "params": {"name": "list_adapters", "arguments": {"extra": 1}},
            },
            -32602,
        ),
        (
            {
                "jsonrpc": "2.0",
                "id": 10,
                "method": "tools/call",
                "params": {
                    "name": "retrieve_doc",
                    "arguments": {"id": "llms.txt", "max_chars": 9000},
                },
            },
            -32602,
        ),
        (
            {
                "jsonrpc": "2.0",
                "id": 11,
                "method": "tools/call",
                "params": {
                    "name": "estimate",
                    "arguments": {
                        "operation": "generate",
                        "target_type": "image",
                        "loras": [{"name": f"lora-{i}"} for i in range(6)],
                    },
                },
            },
            -32602,
        ),
        (
            {
                "jsonrpc": "2.0",
                "id": 12,
                "method": "tools/call",
                "params": {"name": "search_docs", "arguments": {"query": ""}},
            },
            -32602,
        ),
        (
            {
                "jsonrpc": "2.0",
                "id": 13,
                "method": "tools/call",
                "params": {"name": "search_docs", "arguments": {"query": "x", "limit": 11}},
            },
            -32602,
        ),
        (
            {
                "jsonrpc": "2.0",
                "id": 14,
                "method": "tools/call",
                "params": {"name": "tools_list_typo", "arguments": {}},
            },
            -32602,
        ),
    ]
    for message, code in cases:
        response = server.handle_message(message)
        assert response["error"]["code"] == code, (message, response)
        if isinstance(message, dict) and "id" in message:
            assert response["id"] == message["id"]
        else:
            assert response["id"] is None


def test_invalid_jsonrpc_ids_are_rejected_before_dispatch(make_server):
    harness = make_server()
    invalid_ids = (
        {},
        {"nested": 1},
        [],
        [1],
        True,
        False,
        float("nan"),
        float("inf"),
        float("-inf"),
    )
    for invalid_id in invalid_ids:
        response = harness.server.handle_message(
            {"jsonrpc": "2.0", "id": invalid_id, "method": "ping"}
        )
        assert response["jsonrpc"] == "2.0"
        assert response["id"] is None, invalid_id
        assert response["error"]["code"] == -32600, invalid_id
        assert "id" in response["error"]["message"].lower()
    # Validation happens before dispatch: an unknown method with an invalid id is still an
    # Invalid Request rather than Method not found.
    response = harness.server.handle_message(
        {"jsonrpc": "2.0", "id": {"bad": True}, "method": "missing/method"}
    )
    assert response["id"] is None
    assert response["error"]["code"] == -32600
    for valid_id in ("text", 0, -1, 1.5, None):
        response = harness.server.handle_message(
            {"jsonrpc": "2.0", "id": valid_id, "method": "ping"}
        )
        assert response == {"jsonrpc": "2.0", "id": valid_id, "result": {}}


def test_tool_handler_errors_are_tool_results_not_protocol_errors(make_server):
    harness = make_server()
    result = call_tool(harness, "get_adapter", {"name": "missing-adapter"})
    assert result["isError"] is True
    unknown = call_tool(harness, "retrieve_doc", {"id": "unknown-id"})
    assert unknown["isError"] is True
    # Unknown-tool and invalid-argument cases stay JSON-RPC errors (checked above).
    response = harness.server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": {"arguments": {}},
        }
    )
    assert response["error"]["code"] == -32602


# ---------------------------------------------------------------------------
# Adapter tools
# ---------------------------------------------------------------------------


def test_list_adapters_compact_rows_filters_and_limit(make_server):
    harness = make_server()
    payload = json.loads(tool_result_text(call_tool(harness, "list_adapters", {})))
    assert payload["count"] == 3
    assert payload["matched"] == 3
    assert payload["returned"] == 3
    assert payload["truncated"] is False
    assert payload["filters"] == {}
    assert all("constraints" not in row for row in payload["adapters"])
    assert {row["name"] for row in payload["adapters"]} == {
        "demo-image-t2i",
        "demo-video-i2v",
        "demo-caption",
    }
    assert [row["name"] for row in payload["adapters"]] == sorted(
        row["name"] for row in payload["adapters"]
    )
    assert "get_adapter" in payload["hint"]

    filtered = json.loads(
        tool_result_text(
            call_tool(
                harness,
                "list_adapters",
                {"operation": "generate", "output_type": "video"},
            )
        )
    )
    assert filtered["matched"] == 1
    assert filtered["adapters"][0]["name"] == "demo-video-i2v"
    assert filtered["filters"] == {"operation": "generate", "output_type": "video"}

    limited = json.loads(tool_result_text(call_tool(harness, "list_adapters", {"limit": 1})))
    assert limited["returned"] == 1
    assert limited["truncated"] is True

    local = json.loads(tool_result_text(call_tool(harness, "list_adapters", {"compute": "local"})))
    assert {row["name"] for row in local["adapters"]} == {"demo-image-t2i", "demo-caption"}

    assert harness.fake.counts == {"GET /v2/adapters": 4}
    assert all(request.url.path == "/v2/adapters" for request in harness.fake.requests)


def test_list_adapters_output_stays_within_budget(make_server, mcp):
    adapters = [
        {
            "name": f"adapter-{index:02d}",
            "model_family": "family-" + ("x" * 60),
            "supported_ops": ["generate", "transform", "edit"],
            "input_types": ["text"],
            "output_type": "image",
            "compute": "local",
            "lora_format": "single",
            "constraints": {"max_width": 2048},
        }
        for index in range(80)
    ]

    def handler(request):
        if request.url.path == "/v2/adapters":
            return httpx.Response(
                200,
                json={"adapters": adapters, "count": len(adapters)},
                request=request,
            )
        return None

    harness = make_server(handler=handler)
    text = tool_result_text(call_tool(harness, "list_adapters", {"limit": 50}))
    assert len(text) <= mcp.MAX_LIST_OUTPUT_CHARS
    payload = json.loads(text)
    assert payload["truncated"] is True
    assert payload["matched"] == 80
    assert payload["returned"] == len(payload["adapters"]) < 50


def test_get_adapter_returns_full_constraints_and_unknown_name(make_server):
    harness = make_server()
    payload = json.loads(
        tool_result_text(call_tool(harness, "get_adapter", {"name": "demo-video-i2v"}))
    )
    adapter = payload["adapter"]
    assert adapter["name"] == "demo-video-i2v"
    assert adapter["constraints"]["max_frames"] == 257
    assert "GET /v2/adapters" in payload["source"]

    unknown = call_tool(harness, "get_adapter", {"name": "missing-adapter"})
    assert unknown["isError"] is True
    text = tool_result_text(unknown)
    assert "Unknown adapter 'missing-adapter'" in text
    assert "demo-image-t2i" in text


def test_get_adapter_output_is_bounded(make_server, mcp):
    huge = {
        "name": "huge",
        "constraints": {"blob": "y" * 9000, "values": [f"item-{i}-" + ("z" * 500) for i in range(80)]},
    }

    def handler(request):
        if request.url.path == "/v2/adapters":
            return httpx.Response(
                200, json={"adapters": [huge], "count": 1}, request=request
            )
        return None

    harness = make_server(handler=handler)
    text = tool_result_text(call_tool(harness, "get_adapter", {"name": "huge"}))
    assert len(text) <= mcp.MAX_ADAPTER_OUTPUT_CHARS
    assert json.loads(text)["truncated"] is True


# ---------------------------------------------------------------------------
# Estimate
# ---------------------------------------------------------------------------


def test_estimate_posts_minimal_body_and_never_generates(make_server):
    harness = make_server()
    result = call_tool(
        harness,
        "estimate",
        {"operation": "generate", "target_type": "image", "prompt": "a cat", "width": 512},
    )
    assert "isError" not in result
    payload = json.loads(tool_result_text(result))
    assert payload["result"]["credits_required"] == 7
    assert "nothing was generated" in payload["note"]
    estimate_requests = [r for r in harness.fake.requests if r.url.path == "/v2/estimate"]
    assert len(estimate_requests) == 1
    request = estimate_requests[0]
    assert request.method == "POST"
    assert json.loads(request.content) == {
        "operation": "generate",
        "target_type": "image",
        "prompt": "a cat",
        "width": 512,
    }
    assert [r.url.path for r in harness.fake.requests] == ["/v2/estimate"]


def test_estimate_output_is_bounded(make_server, mcp):
    def handler(request):
        if request.url.path == "/v2/estimate":
            return httpx.Response(
                200,
                json={
                    "adapter": "a" * 500,
                    "credits_required": 1,
                    "constraints": {"list": ["y" * 500 for _ in range(100)]},
                },
                request=request,
            )
        return None

    harness = make_server(handler=handler)
    text = tool_result_text(
        call_tool(harness, "estimate", {"operation": "generate", "target_type": "image"})
    )
    assert len(text) <= mcp.MAX_ESTIMATE_OUTPUT_CHARS
    payload = json.loads(text)
    assert payload["truncated"] is True


def test_estimate_422_maps_to_validation_error(make_server):
    def handler(request):
        if request.url.path == "/v2/estimate":
            return httpx.Response(
                422,
                json={
                    "detail": [
                        {
                            "loc": ["body", "operation"],
                            "msg": "Input should be 'generate', 'transform' or 'edit'",
                            "type": "enum",
                        }
                    ]
                },
                request=request,
            )
        return None

    harness = make_server(handler=handler)
    result = call_tool(
        harness, "estimate", {"operation": "generate", "target_type": "image"}
    )
    assert result["isError"] is True
    text = tool_result_text(result)
    assert "Validation failed (HTTP 422)" in text
    assert "body.operation" in text
    assert "Input should be" in text


# ---------------------------------------------------------------------------
# HTTP error handling and configuration
# ---------------------------------------------------------------------------


def test_http_404_maps_to_tool_error(make_server):
    def handler(request):
        if request.url.path == "/v2/adapters":
            return httpx.Response(404, json={"detail": "no such route"}, request=request)
        return None

    harness = make_server(handler=handler)
    result = call_tool(harness, "list_adapters", {})
    assert result["isError"] is True
    assert "Not found (HTTP 404) for GET /v2/adapters: no such route" in tool_result_text(result)


def test_timeout_uses_configured_timeout(make_server):
    def handler(request):
        raise httpx.ReadTimeout("simulated timeout", request=request)

    harness = make_server(handler=handler, timeout=1.75)
    result = call_tool(harness, "get_llms_txt", {})
    assert result["isError"] is True
    text = tool_result_text(result)
    assert "timed out after 1.75s" in text
    assert "OELALA_MCP_TIMEOUT_SECONDS" in text


def test_connection_error_and_invalid_json(make_server):
    def connect_handler(request):
        raise httpx.ConnectError("connection refused", request=request)

    harness = make_server(handler=connect_handler)
    result = call_tool(harness, "get_llms_txt", {})
    assert result["isError"] is True
    text = tool_result_text(result)
    assert "Could not reach the Oelala API at http://api.test.invalid" in text
    assert "ConnectError" in text

    def bad_json_handler(request):
        if request.url.path == "/v2/adapters":
            return httpx.Response(
                200,
                text="{not-json",
                headers={"content-type": "application/json"},
                request=request,
            )
        return None

    bad = make_server(handler=bad_json_handler)
    result = call_tool(bad, "list_adapters", {})
    assert result["isError"] is True
    assert "invalid JSON for /v2/adapters" in tool_result_text(result)


def test_oversized_response_is_refused(make_server, mcp):
    harness = make_server()
    with pytest.raises(mcp.DiscoveryError, match="exceeded the 10-byte"):
        harness.server.client._request("GET", "/v2/adapters", max_bytes=10)


def test_request_streams_and_stops_once_budget_is_exceeded(make_server, mcp):
    oversized_stream = GuardedStream([b"01234567"] * 50)

    def oversized_handler(request):
        if request.url.path == "/v2/adapters":
            return httpx.Response(200, stream=oversized_stream, request=request)
        return None

    harness = make_server(handler=oversized_handler)
    with pytest.raises(mcp.DiscoveryError, match="exceeded the 10-byte"):
        harness.server.client._request("GET", "/v2/adapters", max_bytes=10)
    assert oversized_stream.closed is True
    assert oversized_stream.yielded == 2
    assert oversized_stream.yielded < len(oversized_stream.chunks)

    early_stream = GuardedStream([b"x" * 64] * 10)

    def early_handler(request):
        return httpx.Response(
            200,
            headers={"content-length": "1000"},
            stream=early_stream,
            request=request,
        )

    early = make_server(handler=early_handler)
    with pytest.raises(mcp.DiscoveryError, match="exceeded the 10-byte"):
        early.server.client._request("GET", "/v2/adapters", max_bytes=10)
    assert early_stream.closed is True
    assert early_stream.yielded == 0

    chunks = [
        b'{"adapters": [',
        b'{"name": "stream-adapter", "model_family": "x", "supported_ops": ["generate"], ',
        b'"input_types": ["text"], "output_type": "image", "compute": "local", ',
        b'"lora_format": "none"}',
        b'], "count": 1}',
    ]
    ok_stream = GuardedStream(chunks)

    def ok_handler(request):
        if request.url.path == "/v2/adapters":
            return httpx.Response(200, stream=ok_stream, request=request)
        return None

    ok_harness = make_server(handler=ok_handler)
    payload = json.loads(tool_result_text(call_tool(ok_harness, "list_adapters", {})))
    assert payload["adapters"][0]["name"] == "stream-adapter"
    assert ok_stream.closed is True
    assert ok_stream.yielded == len(chunks)


def test_config_from_env_defaults_and_overrides(mcp, tmp_path):
    default = mcp.Config.from_env({})
    assert default.base_url == "https://api.oelala.xyz"
    assert default.timeout_seconds == mcp.DEFAULT_TIMEOUT_SECONDS
    docs = tmp_path / "checkout"
    docs.mkdir()
    config = mcp.Config.from_env(
        {
            "OELALA_API_BASE_URL": "http://api.example.test.invalid/prefix/",
            "OELALA_MCP_TIMEOUT_SECONDS": "2.5",
            "OELALA_MCP_DOCS_ROOT": str(docs),
        }
    )
    assert config.base_url == "http://api.example.test.invalid/prefix"
    assert config.timeout_seconds == 2.5
    assert config.docs_root == docs


@pytest.mark.parametrize(
    "env",
    [
        {"OELALA_API_BASE_URL": "ftp://api.example.test.invalid"},
        {"OELALA_API_BASE_URL": "not-a-url"},
        {"OELALA_API_BASE_URL": "https://user:secret@api.example.test.invalid"},
        {"OELALA_API_BASE_URL": "https://api.example.test.invalid?x=1"},
        {"OELALA_API_BASE_URL": "https://api.example.test.invalid#frag"},
        {"OELALA_MCP_TIMEOUT_SECONDS": "0"},
        {"OELALA_MCP_TIMEOUT_SECONDS": "-2"},
        {"OELALA_MCP_TIMEOUT_SECONDS": "nan"},
        {"OELALA_MCP_TIMEOUT_SECONDS": "inf"},
        {"OELALA_MCP_TIMEOUT_SECONDS": "abc"},
    ],
)
def test_invalid_config_rejected(mcp, env):
    with pytest.raises(mcp.ConfigError):
        mcp.Config.from_env(env)


def test_invalid_docs_root_and_bool_timeout_rejected(mcp, tmp_path):
    with pytest.raises(mcp.ConfigError):
        mcp.Config.from_env({"OELALA_MCP_DOCS_ROOT": str(tmp_path / "missing")})
    with pytest.raises(mcp.ConfigError):
        mcp.Config(base_url="http://api.example.test.invalid", timeout_seconds=True)


def test_configured_base_url_prefix_is_used(make_server):
    def handler(request):
        if request.url.path == "/prefix/v2/adapters":
            return httpx.Response(
                200,
                json={"adapters": SAMPLE_ADAPTERS, "count": len(SAMPLE_ADAPTERS)},
                request=request,
            )
        return httpx.Response(404, json={"detail": "not found"}, request=request)

    harness = make_server(
        handler=handler, base_url="http://api.example.test.invalid/prefix/"
    )
    result = call_tool(harness, "list_adapters", {})
    assert "isError" not in result
    assert harness.fake.requests[0].url == httpx.URL(
        "http://api.example.test.invalid/prefix/v2/adapters"
    )


def test_public_requests_send_no_credentials_and_hit_only_fixed_paths(make_server, mcp):
    harness = make_server()
    call_tool(harness, "list_adapters", {})
    call_tool(harness, "get_adapter", {"name": "demo-image-t2i"})
    call_tool(harness, "estimate", {"operation": "generate", "target_type": "image"})
    call_tool(harness, "get_llms_txt", {})
    call_tool(harness, "search_docs", {"query": "estimate", "kind": "all"})
    call_tool(harness, "retrieve_doc", {"id": "openapi:/v2/estimate#post"})
    paths = {request.url.path for request in harness.fake.requests}
    assert paths <= {"/v2/adapters", "/v2/estimate", "/llms.txt", "/openapi.json"}
    assert paths == {"/v2/adapters", "/v2/estimate", "/llms.txt", "/openapi.json"}
    for request in harness.fake.requests:
        header_names = {name.lower() for name in request.headers}
        assert "authorization" not in header_names
        assert "x-api-key" not in header_names
    source = SERVER_PATH.read_text(encoding="utf-8")
    assert "OELALA_API_KEY" not in source
    assert mcp.DEFAULT_BASE_URL == "https://api.oelala.xyz"
    assert "OELALA_API_BASE_URL" in source
    assert not re.search(
        r"\b(?:10|192\.168|172\.(?:1[6-9]|2\d|3[01]))\.\d+\.\d+\.\d+\b", source
    )
    assert "localhost" not in source
    assert "127.0.0.1" not in source


# ---------------------------------------------------------------------------
# llms.txt and docs search/retrieve
# ---------------------------------------------------------------------------


def test_get_llms_txt_returns_agent_index(make_server, mcp):
    harness = make_server()
    result = call_tool(harness, "get_llms_txt", {})
    assert result["content"][0]["text"] == SAMPLE_LLMS_TXT
    assert len(result["content"][0]["text"]) <= mcp.MAX_LLMS_OUTPUT_CHARS


def test_get_llms_txt_is_bounded(make_server, mcp):
    def handler(request):
        if request.url.path == "/llms.txt":
            return httpx.Response(
                200, text="# Oelala\n" + ("x" * 9000), request=request
            )
        return None

    harness = make_server(handler=handler)
    text = tool_result_text(call_tool(harness, "get_llms_txt", {}))
    assert text.endswith("[truncated at 8000 characters]")
    assert len(text) == mcp.MAX_LLMS_OUTPUT_CHARS + len(
        "\n\n[truncated at 8000 characters]"
    )


def test_search_docs_returns_bounded_repo_snippets(make_server, mcp):
    harness = make_server()
    text = tool_result_text(
        call_tool(harness, "search_docs", {"query": "unique_word_501", "kind": "repo"})
    )
    assert len(text) <= mcp.MAX_SEARCH_OUTPUT_CHARS
    payload = json.loads(text)
    assert payload["kind"] == "repo"
    assert payload["total_matches"] == 3
    ids = {item["id"] for item in payload["results"]}
    assert ids == {"doc:docs/guide.md", "doc:docs/nested/deep.md", "doc:README.md"}
    for item in payload["results"]:
        assert set(item) == {"id", "kind", "title", "snippet"}
        assert item["kind"] == "repo"
        assert len(item["snippet"]) <= mcp.MAX_SNIPPET_CHARS
    assert "TOP_SECRET_MARKER" not in text

    limited = json.loads(
        tool_result_text(
            call_tool(harness, "search_docs", {"query": "unique_word_501", "kind": "repo", "limit": 1})
        )
    )
    assert limited["returned"] == 1
    assert limited["total_matches"] == 3
    assert limited["truncated"] is True


def test_search_docs_title_match_ranks_heading_section(make_server):
    harness = make_server()
    payload = json.loads(
        tool_result_text(
            call_tool(harness, "search_docs", {"query": "Estimating credits", "kind": "repo"})
        )
    )
    assert payload["results"]
    top = payload["results"][0]
    assert top["id"] == "doc:docs/guide.md"
    assert "Estimating credits" in top["title"]


def test_search_docs_kind_all_includes_llms_openapi_and_repo(make_server, mcp):
    harness = make_server()
    text = tool_result_text(
        call_tool(harness, "search_docs", {"query": "estimate credits", "kind": "all", "limit": 10})
    )
    assert len(text) <= mcp.MAX_SEARCH_OUTPUT_CHARS
    payload = json.loads(text)
    assert payload["kind"] == "all"
    assert payload["returned"] == len(payload["results"])
    kinds = {item["kind"] for item in payload["results"]}
    assert {"repo", "llms", "openapi"} <= kinds
    ids = {item["id"] for item in payload["results"]}
    assert "llms.txt" in ids
    assert "openapi:/v2/estimate#post" in ids
    assert "warnings" not in payload
    assert "POST /v2/generate" not in json.dumps(payload)


def test_search_docs_llms_source(make_server):
    harness = make_server()
    payload = json.loads(
        tool_result_text(
            call_tool(harness, "search_docs", {"query": "estimate", "kind": "llms", "limit": 2})
        )
    )
    assert payload["kind"] == "llms"
    assert payload["results"]
    assert all(item["id"] == "llms.txt" and item["kind"] == "llms" for item in payload["results"])
    assert payload["returned"] <= 2
    retrieved = json.loads(tool_result_text(call_tool(harness, "retrieve_doc", {"id": "llms.txt"})))
    assert retrieved["content"] == SAMPLE_LLMS_TXT
    assert retrieved["total_chars"] == len(SAMPLE_LLMS_TXT)


def test_search_docs_no_matches_and_empty_tokens(make_server):
    harness = make_server()
    payload = json.loads(
        tool_result_text(
            call_tool(harness, "search_docs", {"query": "zzzunmatchedterm", "kind": "repo"})
        )
    )
    assert payload["results"] == []
    assert payload["total_matches"] == 0
    empty_terms = json.loads(
        tool_result_text(call_tool(harness, "search_docs", {"query": "!!!", "kind": "all"}))
    )
    assert empty_terms["results"] == []
    assert "no searchable terms" in empty_terms["note"].lower()


def test_openapi_docs_only_expose_agent_surfaces(make_server):
    harness = make_server()
    for query in ("comfyui", "admin"):
        payload = json.loads(
            tool_result_text(
                call_tool(harness, "search_docs", {"query": query, "kind": "openapi"})
            )
        )
        assert payload["results"] == [], query
        assert payload["total_matches"] == 0
    for blocked in (
        "openapi:/comfyui/queue",
        "openapi:/comfyui/queue#get",
        "openapi:/api/admin/users",
    ):
        result = call_tool(harness, "retrieve_doc", {"id": blocked})
        assert result["isError"] is True, blocked
        assert "agent-facing OpenAPI surface" in tool_result_text(result)
    estimate = call_tool(harness, "retrieve_doc", {"id": "openapi:/v2/estimate#post"})
    assert "isError" not in estimate
    content = json.loads(tool_result_text(estimate))["content"]
    assert content.startswith("POST /v2/estimate")
    assert "Summary: Estimate credit cost" in content
    assert "operation (required): string; enum: " + ", ".join(REAL_OPERATIONS) in content
    assert "target_type (required): string; enum: image, video, audio, text" in content
    assert "prompt: string; default: \"\"" in content
    assert "width: integer | null" in content
    assert "X-Request-ID" in content
    assert "Responses: 200, 422" in content
    by_path = json.loads(
        tool_result_text(call_tool(harness, "retrieve_doc", {"id": "openapi:/v2/estimate"}))
    )["content"]
    assert "POST /v2/estimate" in by_path
    wrong_method = call_tool(harness, "retrieve_doc", {"id": "openapi:/v2/estimate#get"})
    assert wrong_method["isError"] is True
    assert "Available methods: POST" in tool_result_text(wrong_method)
    missing_path = call_tool(harness, "retrieve_doc", {"id": "openapi:/v2/missing"})
    assert missing_path["isError"] is True
    assert "OpenAPI path not found" in tool_result_text(missing_path)

    webhooks = json.loads(
        tool_result_text(
            call_tool(harness, "search_docs", {"query": "webhook", "kind": "openapi"})
        )
    )
    assert any(item["id"] == "openapi:/webhooks#get" for item in webhooks["results"])
    health = json.loads(
        tool_result_text(
            call_tool(harness, "search_docs", {"query": "health", "kind": "openapi"})
        )
    )
    assert any(item["id"] == "openapi:/health#get" for item in health["results"])


def test_openapi_document_is_cached(make_server):
    harness = make_server()
    call_tool(harness, "search_docs", {"query": "estimate", "kind": "openapi"})
    call_tool(harness, "search_docs", {"query": "webhook", "kind": "openapi"})
    call_tool(harness, "retrieve_doc", {"id": "openapi:/v2/estimate#post"})
    assert harness.fake.counts["GET /openapi.json"] == 1


def test_retrieve_doc_chunks_and_continues(make_server, docs_root, mcp):
    harness = make_server()
    full = (docs_root / "docs" / "guide.md").read_text(encoding="utf-8")
    first = json.loads(
        tool_result_text(
            call_tool(
                harness,
                "retrieve_doc",
                {"id": "doc:docs/guide.md", "max_chars": mcp.MIN_RETRIEVE_CHARS},
            )
        )
    )
    assert first["id"] == "doc:docs/guide.md"
    assert first["kind"] == "repo"
    assert first["offset"] == 0
    assert first["next_offset"] == mcp.MIN_RETRIEVE_CHARS
    assert len(first["content"]) == mcp.MIN_RETRIEVE_CHARS
    assert first["truncated"] is True
    assert first["total_chars"] == len(full)
    pieces = [first["content"]]
    offset = first["next_offset"]
    last = first
    guard = 0
    while offset is not None:
        guard += 1
        assert guard < 100
        last = json.loads(
            tool_result_text(
                call_tool(
                    harness,
                    "retrieve_doc",
                    {"id": "doc:docs/guide.md", "max_chars": 200, "offset": offset},
                )
            )
        )
        assert last["offset"] == offset
        pieces.append(last["content"])
        offset = last["next_offset"]
    assert "".join(pieces) == full
    assert last["truncated"] is False
    beyond = json.loads(
        tool_result_text(
            call_tool(
                harness,
                "retrieve_doc",
                {"id": "doc:docs/guide.md", "offset": 100000},
            )
        )
    )
    assert beyond["content"] == ""
    assert beyond["next_offset"] is None


def test_retrieve_doc_unknown_id_lists_forms(make_server):
    harness = make_server()
    result = call_tool(harness, "retrieve_doc", {"id": "bogus"})
    assert result["isError"] is True
    text = tool_result_text(result)
    assert "Unknown document id 'bogus'" in text
    assert "'llms.txt'" in text
    assert "'doc:<repo-path>'" in text
    assert "'openapi:<path>#<method>'" in text


def test_search_retrieve_roundtrip_preserves_long_repo_doc_ids(make_server, tmp_path):
    root = tmp_path / "long_checkout"
    nested = root / "docs"
    for level in range(4):
        nested = nested / (f"level-{level}-" + "a" * (70 + level))
    nested = nested / ("guide-" + "c" * 30 + ".md")
    nested.parent.mkdir(parents=True)
    nested.write_text(
        "# Long path guide\n\nlong_path_marker_501 describes adapters in a deeply nested document.\n",
        encoding="utf-8",
    )
    expected_id = f"doc:{nested.relative_to(root).as_posix()}"
    assert len(expected_id) > 300
    harness = make_server(docs_root_value=root)
    payload = json.loads(
        tool_result_text(
            call_tool(
                harness,
                "search_docs",
                {"query": "long_path_marker_501", "kind": "repo", "limit": 1},
            )
        )
    )
    assert payload["results"][0]["id"] == expected_id
    retrieved = json.loads(
        tool_result_text(call_tool(harness, "retrieve_doc", {"id": expected_id}))
    )
    assert retrieved["id"] == expected_id
    assert "long_path_marker_501" in retrieved["content"]


def test_search_retrieve_roundtrip_preserves_long_openapi_ids(make_server):
    long_path = "/v2/" + ("segment-abc/" * 25) + "estimate"
    spec = {
        "openapi": "3.1.0",
        "paths": {
            long_path: {
                "post": {
                    "summary": "Long path estimate",
                    "description": "Credit estimate for a long nested path.",
                    "responses": {"200": {"description": "ok"}},
                }
            }
        },
    }

    def handler(request):
        if request.url.path == "/openapi.json":
            return httpx.Response(200, json=spec, request=request)
        return None

    harness = make_server(handler=handler)
    expected_id = f"openapi:{long_path}#post"
    assert len(expected_id) > 300
    payload = json.loads(
        tool_result_text(
            call_tool(
                harness,
                "search_docs",
                {"query": "long path estimate", "kind": "openapi"},
            )
        )
    )
    assert [item["id"] for item in payload["results"]] == [expected_id]
    retrieved = json.loads(
        tool_result_text(call_tool(harness, "retrieve_doc", {"id": expected_id}))
    )
    assert retrieved["kind"] == "openapi"
    assert f"POST {long_path}" in retrieved["content"]


def test_repo_docs_restrict_paths_and_never_expose_secret(make_server):
    harness = make_server()
    payload = json.loads(
        tool_result_text(
            call_tool(harness, "search_docs", {"query": "TOP_SECRET_MARKER", "kind": "repo"})
        )
    )
    assert payload["total_matches"] == 0
    assert "TOP_SECRET_MARKER" not in json.dumps(payload["results"])
    for bad_id in (
        "doc:../secret.md",
        "doc:secret.md",
        "doc:/etc/passwd",
        "doc:docs/../secret.md",
        "doc:docs/guide.md/../../secret.md",
        "doc:docs\\guide.md",
    ):
        result = call_tool(harness, "retrieve_doc", {"id": bad_id})
        assert result["isError"] is True, bad_id
        assert "TOP_SECRET_MARKER" not in tool_result_text(result)


def test_repo_docs_skip_symlinks(make_server, docs_root):
    link = docs_root / "docs" / "escape.md"
    try:
        link.symlink_to("../secret.md")
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are not supported on this platform")
    harness = make_server()
    payload = json.loads(
        tool_result_text(
            call_tool(harness, "search_docs", {"query": "TOP_SECRET_MARKER", "kind": "repo"})
        )
    )
    assert payload["results"] == []
    result = call_tool(harness, "retrieve_doc", {"id": "doc:docs/escape.md"})
    assert result["isError"] is True


def test_repo_docs_unavailable_without_docs_root(make_server):
    harness = make_server(docs_root_value=None)
    result = call_tool(harness, "search_docs", {"query": "anything", "kind": "repo"})
    assert "isError" not in result
    payload = json.loads(tool_result_text(result))
    assert payload["results"] == []
    assert "OELALA_MCP_DOCS_ROOT" in payload["note"]
    retrieve = call_tool(harness, "retrieve_doc", {"id": "doc:docs/guide.md"})
    assert retrieve["isError"] is True
    assert "Repository docs are not available" in tool_result_text(retrieve)


def test_search_docs_degrades_when_a_remote_source_fails(make_server, tmp_path):
    def remote_down(request):
        if request.url.path in ("/llms.txt", "/openapi.json"):
            return httpx.Response(503, json={"detail": "maintenance"}, request=request)
        return None

    harness = make_server(handler=remote_down)
    degraded = call_tool(harness, "search_docs", {"query": "unique_word_501", "kind": "all"})
    assert "isError" not in degraded
    payload = json.loads(tool_result_text(degraded))
    assert payload["results"]
    assert payload["warnings"]
    assert any("503" in warning for warning in payload["warnings"])
    assert any(item["kind"] == "repo" for item in payload["results"])

    explicit_openapi = call_tool(harness, "search_docs", {"query": "estimate", "kind": "openapi"})
    assert explicit_openapi["isError"] is True
    assert "Service unavailable (HTTP 503) for GET /openapi.json: maintenance" in (
        tool_result_text(explicit_openapi)
    )
    explicit_llms = call_tool(harness, "search_docs", {"query": "estimate", "kind": "llms"})
    assert explicit_llms["isError"] is True
    assert "Service unavailable (HTTP 503) for GET /llms.txt: maintenance" in (
        tool_result_text(explicit_llms)
    )
    direct = call_tool(harness, "get_llms_txt", {})
    assert direct["isError"] is True
    assert "HTTP 503" in tool_result_text(direct)

    empty = tmp_path / "empty_checkout"
    empty.mkdir()
    empty_harness = make_server(handler=remote_down, docs_root_value=empty)
    none_available = call_tool(empty_harness, "search_docs", {"query": "anything", "kind": "all"})
    assert none_available["isError"] is True
    assert "could not load any source" in tool_result_text(none_available)


# ---------------------------------------------------------------------------
# stdio transport
# ---------------------------------------------------------------------------


def test_serve_stdio_supports_content_length_framing_and_reports_parse_errors(make_server, mcp):
    harness = make_server()
    ping_text = json.dumps({"jsonrpc": "2.0", "id": "frame-1", "method": "ping"})
    framed = (
        f"Content-Length: {len(ping_text.encode('utf-8'))}\r\n"
        "Content-Type: application/json\r\n\r\n" + ping_text
    ).encode("utf-8")
    notification = (
        json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}).encode() + b"\n"
    )
    stdin = io.BytesIO(b"\n" + framed + notification + b"not-json\n")
    stdout = io.BytesIO()
    return_code = mcp.serve_stdio(harness.server, stdin=stdin, stdout=stdout)
    assert return_code == 0
    responses = [
        json.loads(line) for line in stdout.getvalue().decode("utf-8").splitlines()
    ]
    assert responses[0] == {"jsonrpc": "2.0", "id": "frame-1", "result": {}}
    assert responses[1]["id"] is None
    assert responses[1]["error"]["code"] == -32700
    assert len(responses) == 2


def test_serve_stdio_newline_framing_in_process(make_server, mcp):
    harness = make_server()
    lines = [
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": "2025-06-18", "clientInfo": {"name": "c"}},
            }
        ),
        json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
        json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}),
    ]
    stdin = io.BytesIO(("\n".join(lines) + "\n").encode("utf-8"))
    stdout = io.BytesIO()
    assert mcp.serve_stdio(harness.server, stdin=stdin, stdout=stdout) == 0
    out_lines = stdout.getvalue().decode("utf-8").splitlines()
    assert len(out_lines) == 2
    first = json.loads(out_lines[0])
    assert first["id"] == 1
    assert first["result"]["protocolVersion"] == "2025-06-18"
    second = json.loads(out_lines[1])
    assert second["id"] == 2
    assert {tool["name"] for tool in second["result"]["tools"]} == EXPECTED_TOOL_NAMES


def test_serve_stdio_survives_deep_json_and_long_integer_frames(make_server, mcp):
    harness = make_server()
    deep_nesting = ("[" * 5000 + "]" * 5000).encode("utf-8") + b"\n"
    long_integer = (
        b'{"jsonrpc":"2.0","id":1,"method":"ping","x":' + b"9" * 5000 + b"}\n"
    )
    ping = json.dumps({"jsonrpc": "2.0", "id": 2, "method": "ping"}).encode() + b"\n"
    stdin = io.BytesIO(deep_nesting + long_integer + ping)
    stdout = io.BytesIO()
    assert mcp.serve_stdio(harness.server, stdin=stdin, stdout=stdout) == 0
    responses = [json.loads(line) for line in stdout.getvalue().decode("utf-8").splitlines()]
    assert len(responses) == 3
    assert responses[0]["id"] is None
    # Deep nesting raises RecursionError on some CPython versions (CI 3.12) and parses
    # into a JSON list on others (3.14); either way it must not kill the loop.
    assert responses[0]["jsonrpc"] == "2.0"
    assert responses[0]["error"]["code"] in (-32700, -32600)
    assert responses[1]["id"] is None
    assert responses[1]["error"]["code"] == -32700
    assert responses[2] == {"jsonrpc": "2.0", "id": 2, "result": {}}


def test_serve_stdio_turns_recursion_error_into_parse_error(make_server, mcp, monkeypatch):
    harness = make_server()
    real_loads = json.loads

    def guarded_loads(raw, *args, **kwargs):
        if raw == '"TRIGGER_RECURSION"':
            raise RecursionError("maximum recursion depth exceeded")
        return real_loads(raw, *args, **kwargs)

    monkeypatch.setattr(mcp.json, "loads", guarded_loads)
    ping = json.dumps({"jsonrpc": "2.0", "id": 7, "method": "ping"}).encode() + b"\n"
    stdin = io.BytesIO(b'"TRIGGER_RECURSION"\n' + ping)
    stdout = io.BytesIO()
    assert mcp.serve_stdio(harness.server, stdin=stdin, stdout=stdout) == 0
    responses = [json.loads(line) for line in stdout.getvalue().decode("utf-8").splitlines()]
    assert len(responses) == 2
    assert responses[0]["id"] is None
    assert responses[0]["error"]["code"] == -32700
    assert responses[1] == {"jsonrpc": "2.0", "id": 7, "result": {}}


def test_serve_stdio_survives_unpaired_surrogate_id_frame(make_server, mcp):
    harness = make_server()
    surrogate_frame = (
        b'{"jsonrpc":"2.0","id":"\\ud800","method":"ping"}\n'
    )
    ping = json.dumps({"jsonrpc": "2.0", "id": 2, "method": "ping"}).encode() + b"\n"
    stdin = io.BytesIO(surrogate_frame + ping)
    stdout = io.BytesIO()
    assert mcp.serve_stdio(harness.server, stdin=stdin, stdout=stdout) == 0
    output_bytes = stdout.getvalue()
    output_bytes.decode("utf-8")  # would raise without ASCII escaping
    assert output_bytes.isascii()
    responses = [json.loads(line) for line in output_bytes.decode("utf-8").splitlines()]
    assert len(responses) == 2
    assert responses[0] == {"jsonrpc": "2.0", "id": "\ud800", "result": {}}
    assert responses[1] == {"jsonrpc": "2.0", "id": 2, "result": {}}


def test_serve_stdio_discards_oversized_newline_frame_and_keeps_serving(make_server, mcp):
    harness = make_server()
    oversized = (
        b'{"jsonrpc":"2.0","id":1,"method":"ping","x":"'
        + b"a" * (mcp.MAX_FRAME_BYTES + 10)
        + b'"}\n'
    )
    ping = json.dumps({"jsonrpc": "2.0", "id": 2, "method": "ping"}).encode() + b"\n"
    stdin = io.BytesIO(oversized + ping)
    stdout = io.BytesIO()
    assert mcp.serve_stdio(harness.server, stdin=stdin, stdout=stdout) == 0
    responses = [json.loads(line) for line in stdout.getvalue().decode("utf-8").splitlines()]
    assert len(responses) == 2
    assert responses[0]["id"] is None
    assert responses[0]["error"]["code"] == -32700
    assert responses[1] == {"jsonrpc": "2.0", "id": 2, "result": {}}


def test_serve_stdio_answers_invalid_requests_and_keeps_serving(make_server, mcp):
    harness = make_server()
    frames = [
        b"{}\n",
        b'{"jsonrpc":"1.0","method":"ping"}\n',
        b'{"jsonrpc":"2.0"}\n',
        json.dumps({"jsonrpc": "2.0", "id": 2, "method": "ping"}).encode() + b"\n",
    ]
    stdin = io.BytesIO(b"".join(frames))
    stdout = io.BytesIO()
    assert mcp.serve_stdio(harness.server, stdin=stdin, stdout=stdout) == 0
    responses = [json.loads(line) for line in stdout.getvalue().decode("utf-8").splitlines()]
    assert len(responses) == 4
    for response in responses[:3]:
        assert response["id"] is None
        assert response["error"]["code"] == -32600
    assert responses[3] == {"jsonrpc": "2.0", "id": 2, "result": {}}


def test_serve_stdio_negotiates_down_and_rejects_batches_and_invalid_ids(make_server, mcp):
    harness = make_server()
    frames = [
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": "2025-03-26", "clientInfo": {"name": "c"}},
            }
        ).encode()
        + b"\n",
        json.dumps(
            [
                {"jsonrpc": "2.0", "id": "a", "method": "ping"},
                {"jsonrpc": "2.0", "id": "b", "method": "ping"},
            ]
        ).encode()
        + b"\n",
        b'{"jsonrpc":"2.0","id":{},"method":"ping"}\n',
        b'{"jsonrpc":"2.0","id":[1],"method":"ping"}\n',
        b'{"jsonrpc":"2.0","id":true,"method":"ping"}\n',
        b'{"jsonrpc":"2.0","id":NaN,"method":"ping"}\n',
        json.dumps({"jsonrpc": "2.0", "id": 2, "method": "ping"}).encode() + b"\n",
    ]
    stdin = io.BytesIO(b"".join(frames))
    stdout = io.BytesIO()
    assert mcp.serve_stdio(harness.server, stdin=stdin, stdout=stdout) == 0
    responses = [json.loads(line) for line in stdout.getvalue().decode("utf-8").splitlines()]
    assert len(responses) == 7
    assert responses[0]["id"] == 1
    assert responses[0]["result"]["protocolVersion"] == "2025-06-18"
    for response in responses[1:6]:
        assert response["jsonrpc"] == "2.0"
        assert response["id"] is None
        assert response["error"]["code"] == -32600
    assert responses[6] == {"jsonrpc": "2.0", "id": 2, "result": {}}


def _run_stdio_server(docs_root, payload_text, env_overrides=None, extra_args=None, cwd=None):
    env = {
        "PATH": os.environ.get("PATH", ""),
        "OELALA_API_BASE_URL": "http://api.test.invalid",
        "OELALA_MCP_DOCS_ROOT": str(docs_root),
        "OELALA_MCP_LOG_LEVEL": "WARNING",
        "PYTHONIOENCODING": "utf-8",
    }
    # Keep the runtime library paths: setup-python on CI finds libpython only via
    # LD_LIBRARY_PATH, so a stripped env makes sys.executable fail to start there.
    for key in (
        "LD_LIBRARY_PATH",
        "DYLD_LIBRARY_PATH",
        "DYLD_FALLBACK_LIBRARY_PATH",
        "PYTHONHOME",
        "SYSTEMROOT",
        "COMSPEC",
        "TMPDIR",
        "TEMP",
        "TMP",
    ):
        if key in os.environ:
            env[key] = os.environ[key]
    if env_overrides:
        env.update(env_overrides)
    args = extra_args or [str(SERVER_PATH)]
    return subprocess.run(
        [sys.executable, *args],
        input=payload_text.encode("utf-8"),
        capture_output=True,
        timeout=30,
        env=env,
        cwd=str(cwd) if cwd else None,
    )


def test_stdio_subprocess_serves_handshake_and_tools_list(docs_root):
    lines = [
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": "2025-06-18", "clientInfo": {"name": "stdio-test", "version": "1"}},
            }
        ),
        json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
        json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}),
        json.dumps({"jsonrpc": "2.0", "id": 3, "method": "ping"}),
    ]
    completed = _run_stdio_server(docs_root, "\n".join(lines) + "\n")
    assert completed.returncode == 0, completed.stderr.decode(errors="replace")
    stderr_text = completed.stderr.decode(errors="replace")
    assert "Traceback" not in stderr_text
    stdout_lines = completed.stdout.decode("utf-8").splitlines()
    assert len(stdout_lines) == 3
    responses = [json.loads(line) for line in stdout_lines]
    assert [response["id"] for response in responses] == [1, 2, 3]
    assert responses[0]["result"]["serverInfo"]["name"] == "oelala-mcp"
    assert responses[0]["result"]["protocolVersion"] == "2025-06-18"
    assert {tool["name"] for tool in responses[1]["result"]["tools"]} == EXPECTED_TOOL_NAMES
    assert responses[2]["result"] == {}


def test_module_entry_point_starts(docs_root):
    payload = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping"}) + "\n"
    completed = _run_stdio_server(
        docs_root,
        payload,
        extra_args=["-m", "oelala_mcp"],
        cwd=MCP_DIR,
    )
    assert completed.returncode == 0, completed.stderr.decode(errors="replace")
    lines = completed.stdout.decode("utf-8").splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0]) == {"jsonrpc": "2.0", "id": 1, "result": {}}


def test_stdio_subprocess_rejects_invalid_configuration(docs_root):
    completed = _run_stdio_server(
        docs_root,
        "",
        env_overrides={"OELALA_API_BASE_URL": "ftp://api.test.invalid"},
    )
    assert completed.returncode == 2
    assert completed.stdout == b""
    assert b"configuration error" in completed.stderr
