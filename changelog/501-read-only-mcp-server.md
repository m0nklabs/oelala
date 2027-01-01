### Added

- Read-only stdio MCP server in `mcp-server/` with a small, context-budgeted discovery
  surface: `list_adapters` and `get_adapter` over public `GET /v2/adapters`, `estimate`
  over public `POST /v2/estimate` (estimate only; never generates), `get_llms_txt` over
  `GET /llms.txt`, and `search_docs`/`retrieve_doc` with bounded progressive disclosure
  over `/llms.txt`, the agent-facing part of `/openapi.json` and repository markdown docs.
- Configurable public base URL, timeout and docs root via `OELALA_API_BASE_URL`,
  `OELALA_MCP_TIMEOUT_SECONDS` and `OELALA_MCP_DOCS_ROOT`. No credentials are read or sent,
  and raw ComfyUI/admin routes are filtered out of the docs index.
- Unit and stdio protocol tests in `tests/test_mcp_server.py` (mocked HTTP and static docs,
  no network), a usage README in `mcp-server/README.md`, and links from `/llms.txt` and
  `sdk/README.md`.

### Fixed

- Protocol negotiation advertises only MCP revision `2025-06-18`; the older
  `2025-03-26`/`2024-11-05` revisions require JSON-RPC batching, which this server does not
  implement. Older clients negotiate down to `2025-06-18` and batch arrays return `-32600`.
- Requests with an invalid JSON-RPC `id` (boolean, object, array or non-finite number) are
  rejected with `-32600` and a null id before dispatch instead of being echoed in a success
  response.
