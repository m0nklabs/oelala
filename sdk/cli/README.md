# Oelala read-only CLI

`oelala-cli` is a small command-line discovery client for the public Oelala API. It
lists adapters, estimates credit cost, reads the catalog and the `/llms.txt`/OpenAPI
discovery documents, and never authenticates, generates, uploads, manages webhooks or
spends credits.

## Install and run

Python 3.9+ and `httpx` (already in the repository's requirements).

```bash
pip install ./sdk/cli
oelala --help

# or from the repository root, without installing:
PYTHONPATH=sdk/cli python -m oelala_cli --help
```

## Commands

| Command | HTTP call | What you get |
|---------|-----------|--------------|
| `oelala adapters` | `GET /v2/adapters` | Table of adapter names, ops, output type, compute target and model family; `--json` prints the raw payload. |
| `oelala estimate ...` | `POST /v2/estimate` | Resolved adapter, `credits_required` and constraints; never executes or charges. |
| `oelala catalog` | `GET /v2/catalog`, falling back to `GET /v2/adapters` on HTTP 404 | Compact catalog summary and the adapter table (`--role loras` / `--role inventory` renders those sections); `--json` prints the raw payload. |
| `oelala docs` | `GET /llms.txt` | The agent-facing plain-text API index. |
| `oelala docs --openapi` | `GET /openapi.json` | Compact title/version/path counts grouped by prefix; `--json` prints the summary object. |

`--json` works before or after the subcommand and writes one JSON document to stdout.
Warnings and errors go to stderr, so stdout stays pipeable.

## Examples

```bash
oelala adapters
oelala --json adapters

oelala estimate --operation generate --target-type image \
  --prompt "a cat riding a unicorn through space" --width 1024 --height 1024
oelala estimate --operation generate --target-type video --frames 97 --fps 24 --json

# Additional GenerationRequest fields: VALUE is parsed as JSON when valid, else a string
oelala estimate --operation generate --target-type image \
  --param loras='[{"name": "detail", "strength": 0.8}]' --json

oelala catalog --role adapters --family ltx
oelala catalog --json

oelala docs
oelala docs --openapi
```

### Estimate parameters

`--operation` (required) is one of `generate`, `transform`, `edit`, `upscale`,
`interpolate`, `swap`, `caption`, `lipsync`, `inpaint`. `--target-type` (required) is one
of `image`, `video`, `audio`, `text`.

Optional scalar flags: `--prompt`, `--negative-prompt`, `--width`, `--height`, `--steps`,
`--cfg`, `--seed`, `--frames`, `--fps`, `--resolution`, `--aspect-ratio`, `--duration`,
`--megapixels`, `--model-variant`, `--quality-mode`, `--adapter-hint` and `--lightning`.
Use repeated `--param KEY=VALUE` for any other `GenerationRequest` field (for example
`loras`); keys are checked against values already set by a flag. The CLI sends only the
fields you specify plus the two required enums.

## Configuration

| Variable or flag | Default | Meaning |
|------------------|---------|---------|
| `OELALA_BASE_URL` (or `OELALA_API_BASE_URL`) | `https://api.oelala.xyz` | API base URL; an optional path prefix is preserved. Must be `http(s)` without credentials, query string or fragment. |
| `--base-url URL` | from env/default | Overrides the environment for one run. |
| `OELALA_CLI_TIMEOUT_SECONDS` | `30` | Per-request timeout in seconds. |
| `--timeout SECONDS` | from env/default | Overrides the environment for one run. |

`OELALA_BASE_URL` takes precedence over `OELALA_API_BASE_URL` when both are set.

## Read-only contract and auth reality

- Only the endpoints above are called. The CLI has no generation, upload, webhook or
  billing commands and never reads `OELALA_API_KEY`, `OELALA_ACCESS_TOKEN` or other
  credentials; requests carry no `Authorization` or `X-API-Key` header.
- Those discovery endpoints are public. `POST /v2/generate` requires a Supabase JWT and
  is intentionally not exposed by this CLI. `oelala_` API keys authenticate only
  `GET /api/v1/credits` and `GET /api/v1/health`; v1 generation endpoints return HTTP 501
  and there is no `/v2/jobs` endpoint.
- `catalog` falls back to `/v2/adapters` only on HTTP 404 (for example on a deployment
  where `/v2/catalog` is not available yet); `--family` and `--role` are not applied to
  the fallback and the CLI warns on stderr.
- The catalog table view is a summary: by default it shows counts plus the adapter table;
  use `--role loras`, `--role inventory` or `--json` for the other sections.

## Errors and exit codes

| Exit code | Meaning |
|-----------|---------|
| `0` | Success. |
| `1` | HTTP error (4xx/5xx, with the server `detail` when present), network failure or timeout. |
| `2` | Invalid usage, arguments or configuration (for example a bad base URL or timeout). |

## Development

Tests live in `tests/test_oelala_cli.py` and mock HTTP with `httpx.MockTransport`; they
do not touch the network. Run from the repository root:

```bash
python -m pytest tests/test_oelala_cli.py -q
ruff check sdk/cli tests/test_oelala_cli.py
```

See the agent skill in [`../skills/oelala/SKILL.md`](../skills/oelala/SKILL.md).
