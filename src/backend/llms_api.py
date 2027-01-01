"""Agent-facing index at ``GET /llms.txt``.

A small, unauthenticated, plain-text (markdown) discovery document that states the
runtime API surfaces and their authentication today. Keep it grounded in the real
routes: no API-key access to V2, no ``/v2/jobs`` endpoint, and the v1 generation
stubs return HTTP 501.
"""

from fastapi import APIRouter
from fastapi.responses import PlainTextResponse

router = APIRouter(tags=["meta"])

LLMS_TXT = """# Oelala

Oelala is an AI media generation platform (image, video, audio) with a FastAPI backend.

## Runtime API surfaces (current state)

- V2 generation API (implemented):
  - `POST /v2/generate` — dispatch a `GenerationRequest`; requires a Supabase JWT
    Bearer token (`Authorization: Bearer <jwt>`). API keys (`X-API-Key`) are not
    accepted on `/v2/*`.
  - `GET /v2/adapters` — list registered adapters and their constraints; public
    (no authentication).
  - `GET /v2/catalog` — public read-only catalog for planning: adapters with
    supported ops, constraints, typed parameter bounds/defaults, model variants
    and credit cost hints; LoRA metadata (trigger words, modes, strengths,
    sources, NSFW flags where known); model inventory (availability,
    quantization, size). Supports `?family=` and `?role=`
    (`all`|`adapters`|`loras`|`inventory`) filters; no authentication.
  - `POST /v2/estimate` — estimate credit cost without executing; public.
- REST API v1 (`/api/v1/*`, API keys via `X-API-Key`):
  - `GET /api/v1/health` — public.
  - `GET /api/v1/credits` — implemented; requires `X-API-Key`.
  - `POST /api/v1/generate`, `GET /api/v1/jobs/{job_id}` and
    `GET /api/v1/jobs/{job_id}/download` — not implemented: require `X-API-Key`
    and always return HTTP 501 without creating a job or charging credits.
- Webhooks: `GET/POST /webhooks`, `GET/PATCH/DELETE /webhooks/{webhook_id}`,
  `GET /webhooks/{webhook_id}/deliveries`, `POST /webhooks/{webhook_id}/test`
  and `GET /webhooks/events/types` require a Supabase JWT Bearer token; API
  keys are not accepted.
- Health (`GET /health`, `GET /health/deep`): public.

There is no API-key access to the V2 API and no `/v2/jobs` endpoint.

## Machine-readable contract and docs

- OpenAPI 3.1 spec: https://github.com/m0nklabs/oelala/blob/main/sdk/openapi.json
- Runtime OpenAPI (all routes): https://api.oelala.xyz/openapi.json
- Interactive API docs: https://api.oelala.xyz/docs
- API v1 guide: https://github.com/m0nklabs/oelala/blob/main/docs/API_v1.md
- SDK and developer resources: https://github.com/m0nklabs/oelala/blob/main/sdk/README.md
- Read-only MCP server (adapters, estimate, docs search/retrieve): https://github.com/m0nklabs/oelala/blob/main/mcp-server/README.md
- Repository: https://github.com/m0nklabs/oelala
"""


@router.get(
    "/llms.txt",
    response_class=PlainTextResponse,
    summary="Agent index (llms.txt)",
    description=(
        "Plain-text markdown index of the runtime API surfaces, their current "
        "authentication, and links to the OpenAPI spec and docs. No authentication."
    ),
)
async def llms_txt() -> str:
    """Return the markdown agent index."""
    return LLMS_TXT
