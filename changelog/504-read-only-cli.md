### Added

- Read-only Oelala CLI in `sdk/cli/` (`oelala` console script or
  `python -m oelala_cli`) with `adapters`, `estimate`, `catalog` (falls back to
  `/v2/adapters` with a warning on HTTP 404) and `docs` (`/llms.txt`, plus
  `--openapi` for a compact `/openapi.json` summary), and a `--json` mode for every
  command. Base URL and timeout are configurable via environment or flags; the CLI has
  no credentials, generation, upload, webhook or billing operations.
- Agent skill `sdk/skills/oelala/SKILL.md` with progressive-disclosure guidance on
  choosing between the HTTP API, CLI and MCP server, the real authentication rules,
  concrete read-only examples and error/limits notes.
- Mocked-HTTP CLI tests in `tests/test_oelala_cli.py` (parsing, table/JSON output,
  4xx/5xx/timeout handling, config, catalog fallback, docs presence) and a README in
  `sdk/cli/README.md`; `sdk/README.md` links the new CLI and skill.
