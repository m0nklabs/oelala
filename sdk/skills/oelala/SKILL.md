---
name: oelala
description: Use the read-only Oelala discovery surfaces (public HTTP API, oelala CLI or MCP server) to list adapters, estimate credit cost, read the catalog, /llms.txt and OpenAPI, and check authentication facts before planning generation. No credentials required.
---

# Oelala discovery (read-only)

Use this skill when you need to know what Oelala can generate, which adapter handles a
request, what it costs, or which API surface is public, without generating anything.

## Start here

- Public, no-auth surfaces: `GET /v2/adapters`, `POST /v2/estimate`,
  `GET /v2/catalog` (when deployed; the CLI falls back to `/v2/adapters` on 404),
  `GET /llms.txt`, `GET /openapi.json`, `GET /api/v1/health`, `GET /health` and
  `GET /health/deep`.
- Never send credentials to these endpoints. None of the discovery tools below reads or
  forwards API keys or JWTs.
- The canonical runtime/auth summary is served at `GET /llms.txt`. Read it when in doubt
  instead of assuming an endpoint exists.

## Pick the right surface

| Surface | Use when | Details |
|---------|----------|---------|
| HTTP API | You can call HTTP directly, or you need authenticated generation | `docs/API_CONTRACT.md`, `sdk/openapi.json`, `GET /openapi.json` |
| `oelala` CLI | You are in a shell and want a compact table or `--json` for scripts | [`sdk/cli/README.md`](../../cli/README.md) |
| MCP server | Your MCP client is connected to the repository's read-only MCP server and wants context-budgeted tools | `mcp-server/README.md` in the repository, when present |

Generation (`POST /v2/generate`) and webhooks need authentication and are intentionally
outside the read-only CLI and MCP discovery surface.

## Authentication reality (matches `/llms.txt`)

- `GET /v2/adapters`, `POST /v2/estimate`, `GET /v2/catalog`, `GET /llms.txt`,
  `GET /openapi.json`, `GET /api/v1/health`, `GET /health` and `GET /health/deep` are
  public and need no authentication.
- `POST /v2/generate` requires a Supabase JWT bearer token
  (`Authorization: Bearer <jwt>`). API keys are not accepted on `/v2/*`.
- `oelala_` API keys (`X-API-Key`) authenticate only `GET /api/v1/credits` and
  `GET /api/v1/health` today. `/api/v1/generate`, `/api/v1/jobs/{job_id}` and
  `/api/v1/jobs/{job_id}/download` return HTTP 501 and charge nothing.
- Webhooks (`/webhooks*`) require a Supabase JWT.
- There is no `/v2/jobs` endpoint. `POST /v2/generate` returns a dispatch acknowledgement
  (`prompt_id`, `status`, `compute_target`, `credits_used`), not a pollable job.

If these statements disagree with `GET /llms.txt` from the target deployment, trust
`/llms.txt` and tell the user about the mismatch.

## CLI quick start

Install from a checkout (Python 3.9+, `httpx`), or run without installing:

```bash
pip install ./sdk/cli          # then: oelala ...
PYTHONPATH=sdk/cli python -m oelala_cli --help
```

```bash
# adapters: table by default, raw JSON with --json
oelala adapters
oelala adapters --json

# estimate: never generates or charges; both enums are required
oelala estimate --operation generate --target-type image \
  --prompt "a cat riding a unicorn through space" --width 1024 --height 1024
oelala estimate --operation generate --target-type video --frames 97 --fps 24 --json

# extra GenerationRequest fields (VALUE is parsed as JSON when valid)
oelala estimate --operation generate --target-type image \
  --param loras='[{"name": "detail", "strength": 0.8}]' --json

# catalog: /v2/catalog with family/role filters; 404 falls back to /v2/adapters
oelala catalog --role adapters --family ltx
oelala catalog --json

# docs: /llms.txt, or a compact /openapi.json summary
oelala docs
oelala docs --openapi
```

Configuration: `OELALA_BASE_URL` (or `OELALA_API_BASE_URL`) overrides the default public
base URL `https://api.oelala.xyz`; `OELALA_CLI_TIMEOUT_SECONDS` sets the per-request
timeout (default 30 s). `--base-url` and `--timeout` override the environment.

`estimate` accepts the V2 `GenerationRequest` enums: `operation` in
`generate|transform|edit|upscale|interpolate|swap|caption|lipsync|inpaint` and
`target_type` in `image|video|audio|text`. Common scalar flags: `--prompt`,
`--negative-prompt`, `--width`, `--height`, `--steps`, `--cfg`, `--seed`, `--frames`,
`--fps`, `--resolution`, `--aspect-ratio`, `--duration`, `--megapixels`,
`--model-variant`, `--quality-mode`, `--adapter-hint` and `--lightning`. Use
`--param KEY=VALUE` for anything else such as LoRA stacks. Read actual parameter
constraints, model variants and cost hints from `/v2/adapters` or `/v2/catalog` rather
than guessing values.

## Direct HTTP examples

```bash
BASE="${OELALA_BASE_URL:-https://api.oelala.xyz}"
curl -s "$BASE/v2/adapters" | jq .
curl -s -X POST "$BASE/v2/estimate" -H 'Content-Type: application/json' \
  -d '{"operation": "generate", "target_type": "image", "prompt": "a cat", "width": 1024, "height": 1024}' | jq .
curl -s "$BASE/v2/catalog?role=adapters&family=ltx" | jq .
curl -s "$BASE/llms.txt"
curl -s "$BASE/openapi.json" | jq '.paths | keys'
```

## Errors, limits and boundaries

- `estimate` is advisory: it resolves the adapter and returns
  `{adapter, credits_required, constraints}`; it never executes, queues or charges.
- CLI exit codes: `0` success, `1` HTTP/network/timeout, `2` usage/configuration.
  Errors go to stderr; `--json` keeps stdout valid JSON (fallback warnings stay on
  stderr).
- `catalog` falls back to `GET /v2/adapters` only on HTTP 404; `--family`/`--role` are
  server-side `/v2/catalog` filters and are ignored on that fallback (the CLI warns).
- Per-request timeout defaults to 30 s; override with `--timeout` or
  `OELALA_CLI_TIMEOUT_SECONDS` on slow networks. No client-side retry loop is built in, so
  handle rate limits and transient failures in the caller.
- Do not fabricate adapter names, parameter values or endpoints: read them from
  `/v2/adapters`, `/v2/catalog`, `/llms.txt` or `/openapi.json`.
- Deeper references: [`sdk/cli/README.md`](../../cli/README.md),
  [`sdk/python/README.md`](../../python/README.md), `docs/API_CONTRACT.md`,
  `docs/API_v1.md` and `sdk/openapi.json`.
