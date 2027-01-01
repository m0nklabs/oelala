# Oelala read-only MCP server

A small, context-budgeted [Model Context Protocol](https://modelcontextprotocol.io) server
that lets agents discover Oelala without any credentials or generation access.

- **Transport:** stdio (newline-delimited JSON-RPC 2.0 on stdin/stdout; `Content-Length`
  framing is also accepted on input). Diagnostics go to stderr only.
- **Read-only:** only the public, unauthenticated endpoints below are called. No API keys or
  tokens are read or sent, and there are no generation, upload, webhook or billing tools.
- **Context-budgeted:** outputs are capped and large documents are retrieved in chunks; the
  full OpenAPI document is never returned in one tool result.

## Tools

| Tool | Purpose | Notes |
|------|---------|-------|
| `list_adapters` | Compact adapter rows from `GET /v2/adapters` | Filters: `operation`, `output_type`, `compute`, `limit` (default 25, max 50). Full constraints are omitted; use `get_adapter`. |
| `get_adapter` | Full metadata and constraints for one adapter by name | Derived from `GET /v2/adapters`. |
| `estimate` | `POST /v2/estimate` for a request without executing it | Requires `operation` (the V2 enum) and `target_type`; accepts the minimal optional parameters `prompt`, `width`, `height`, `frames`, `fps`, `steps`, `cfg`, `seed`, `resolution`, `aspect_ratio`, `duration`, `model_variant`, `quality_mode`, `adapter_hint`, `loras`. Never generates or charges. |
| `get_llms_txt` | `GET /llms.txt` | Bounded to 8000 characters. |
| `search_docs` | Search bounded snippets with progressive disclosure | `query`, optional `kind` (`all`, `llms`, `openapi`, `repo`) and `limit` (default 5, max 10). |
| `retrieve_doc` | Retrieve bounded document/operation content by id | Ids: `llms.txt`, `openapi:<path>#<method>` (or `openapi:<path>`), `doc:<repo-path>`. `max_chars` default 4000 (200–8000), plus `offset` for continuation. |

### Docs search and the OpenAPI surface

`search_docs` and `retrieve_doc` cover three sources:

1. `/llms.txt` (fetched from the configured API base URL).
2. The agent-facing part of `/openapi.json`: paths under `/v2/`, `/api/v1/`, `/webhooks`,
   `/health` and `/llms.txt`. Raw ComfyUI, admin, billing, user and storage routes are
   deliberately filtered out of the docs index.
3. Local repository markdown docs when running from a checkout: `docs/**/*.md`,
   `sdk/**/*.md`, `README.md` and `mcp-server/README.md`. Symlinks are skipped so a link
   under `docs/` cannot pull an arbitrary file into the searchable set.

When `kind=all` and a remote source fails, available repository results are still returned
with a `warnings` list; explicit `kind=llms` / `kind=openapi` calls report the failure as a
tool error. The OpenAPI document is cached in memory for 300 seconds per server process.
If repository docs are not present (for example an installed copy without a checkout),
`kind=repo` returns an explanatory note instead of failing.

## Configuration

Everything is configured through environment variables; nothing private is hardcoded.

| Variable | Default | Meaning |
|----------|---------|---------|
| `OELALA_API_BASE_URL` | `https://api.oelala.xyz` | Public Oelala API base URL. Must be `http(s)`, without credentials, query string or fragment. A path prefix is allowed. |
| `OELALA_MCP_TIMEOUT_SECONDS` | `10` | Per-request HTTP timeout in seconds (positive number). |
| `OELALA_MCP_DOCS_ROOT` | repository root derived from this file | Checkout root used for repository markdown docs. Must be an existing directory. |
| `OELALA_MCP_LOG_LEVEL` | `INFO` | stderr log level (`DEBUG`, `INFO`, `WARNING`, …). |

## Requirements and running

The server uses the Python standard library plus `httpx` (already pinned in
`requirements.txt`); no additional package is required. Python 3.10+.

Run it from a checkout:

```bash
python mcp-server/oelala_mcp/server.py
# or, from the mcp-server directory:
python -m oelala_mcp
```

Register it with an MCP client (example; replace the placeholder with your checkout path):

```json
{
  "mcpServers": {
    "oelala": {
      "command": "python",
      "args": ["/path/to/oelala/mcp-server/oelala_mcp/server.py"],
      "env": {
        "OELALA_API_BASE_URL": "https://api.oelala.xyz"
      }
    }
  }
}
```

## Error handling and protocol

- MCP methods: `initialize` (protocol version `2025-06-18`), `notifications/initialized`,
  `ping`, `tools/list`, `tools/call`. Clients requesting an older revision such as
  `2025-03-26` are negotiated down to `2025-06-18`; JSON-RPC batch arrays are rejected with
  `-32600` because the older batching revisions are not advertised.
- Unknown tools and invalid arguments return JSON-RPC `-32602`; unknown methods return
  `-32601`; malformed JSON returns `-32700`; request ids that are booleans, objects, arrays
  or non-finite numbers are rejected with `-32600` and a null id.
- Stdio input frames are capped at 1 MB and `Content-Length` headers at 64 KB. An oversized
  newline-delimited frame is drained through its newline and answered with a `-32700` parse
  error, so the next request is still served.
- API failures (404, 422, 503, timeouts, unreachable host, invalid JSON, oversized
  responses) are mapped to concise tool results with `isError: true`.
- Success responses are streamed and the stream is closed as soon as decoded bytes exceed
  the 5 MB response cap (a declared `Content-Length` over the cap is rejected before reading);
  error bodies are read up to 64 KB for a concise message. The client only ever calls
  `/v2/adapters`, `/v2/estimate`, `/llms.txt` and `/openapi.json`.

## Tests

```bash
python -m pytest tests/test_mcp_server.py -q
ruff check mcp-server tests/test_mcp_server.py
```

The tests use `httpx.MockTransport` and temporary documentation files; the stdio subprocess
tests only exercise handshake/list/ping, so no network access is needed.
