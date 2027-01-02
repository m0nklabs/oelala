### Added

- Added `tests/test_contract_parity.py`, a CI-safe cross-surface parity guard that fails when
  the Python/JavaScript SDKs, CLI or MCP server reference an API path that does not resolve to a
  runtime OpenAPI path, when a public V2 operation is missing from `GET /llms.txt` or
  `docs/API_CONTRACT.md`, or when the curated `sdk/openapi.json` drifts from the runtime V2
  surface. Includes syntax-aware extraction helpers with unit tests and minimal, documented
  allowlists.
