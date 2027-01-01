# API Contract Spine

Machine-readable API contract and agent-discovery entry points.

## OpenAPI 3.1 spec (`sdk/openapi.json`)

- Documents the real V2 generation surface: `POST /v2/generate`, `GET /v2/adapters`
  and `POST /v2/estimate`. V2 schemas are derived from
  `src/backend/generation/types.py` (`GenerationRequest`, `GenerationResult`,
  `AdapterConstraints`, `LoraStackItem`, enums) plus the adapters/estimate response
  shapes (`AdapterInfo`, `AdaptersResponse`, `EstimateResponse`).
- Documents webhook management (`/webhooks/*`), the API v1 surface (`/api/v1/*`),
  `/health`, `/health/deep` and `GET /llms.txt`.
- The three API v1 generation/job/download operations remain documented as not
  implemented (`deprecated: true`, `x-not-implemented: true`, HTTP 501).
- `components.securitySchemes` defines `HTTPBearer` (JWT bearer, for
  `POST /v2/generate` and `/webhooks/*`) and `APIKeyHeader` (`X-API-Key`, for
  authenticated `/api/v1/*` routes). Per-operation `security` is set on every
  authenticated operation; public operations (`GET /v2/adapters`,
  `POST /v2/estimate`, `GET /api/v1/health`, `GET /health`, `GET /health/deep`,
  `GET /llms.txt`) declare no security requirement. API-key access is never
  claimed for `/v2/*`; V2 generation is JWT-only.

## Contract-parity test

`tests/test_api_contract_openapi.py` imports the FastAPI app and checks the spec
against runtime OpenAPI paths:

- every documented path+method resolves to a real route;
- the required agent surface is present in the spec and runtime;
- security schemes are defined, referenced schemes resolve, and per-operation auth
  matches runtime behaviour;
- every operation has a unique `operationId` and non-empty responses with
  descriptions; local `$ref`s resolve;
- V2 schemas track the Pydantic models in `src/backend/generation/types.py`;
- the v1 stubs stay truthful (`501`, `deprecated`, `x-not-implemented`);
- `GET /llms.txt` returns 200 `text/plain` with the truthful surface/auth summary.

## `GET /llms.txt`

Public plain-text markdown index (`text/plain`) summarizing the real API surfaces
and their authentication today, linking to `sdk/openapi.json`, `docs/API_v1.md`,
the SDK docs and the runtime interactive docs. Implemented in
`src/backend/llms_api.py` and included from `src/backend/app.py`.
