### Changed
- Recorded the MCP protocol-advertisement and JSON-RPC `id` lesson in `AGENTS.md` (Learned
  lessons): advertise only protocol revisions whose required JSON-RPC features are implemented
  (2025-06-18 removed batching), and validate the JSON-RPC `id` before dispatch so boolean,
  object, array and non-finite float ids return `-32600` with `id: null`. `CLAUDE.md` and
  `.goosehints` were resynced with `scripts/sync-agent-docs.sh`. Docs-only follow-up of
  issue #501 / PR #502 (issue #507).
