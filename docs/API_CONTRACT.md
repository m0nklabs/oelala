# API Contract Spine

Machine-readable API contract and agent-discovery entry points.

## OpenAPI 3.1 spec (`sdk/openapi.json`)

- Documents the real V2 generation surface: `POST /v2/generate`, `GET /v2/adapters`,
  `GET /v2/catalog` and `POST /v2/estimate`. V2 schemas are derived from
  `src/backend/generation/types.py` (`GenerationRequest`, `GenerationResult`,
  `AdapterConstraints`, `LoraStackItem`, enums) plus the adapters/estimate response
  shapes (`AdapterInfo`, `AdaptersResponse`, `EstimateResponse`) and the catalog
  response shapes (`CatalogResponse` and its `Catalog*` component models, which
  mirror `src/backend/generation/catalog.py`).
- Documents webhook management (`/webhooks/*`), the API v1 surface (`/api/v1/*`),
  `/health`, `/health/deep` and `GET /llms.txt`.
- The three API v1 generation/job/download operations remain documented as not
  implemented (`deprecated: true`, `x-not-implemented: true`, HTTP 501).
- `components.securitySchemes` defines `HTTPBearer` (JWT bearer, for
  `POST /v2/generate` and `/webhooks/*`) and `APIKeyHeader` (`X-API-Key`, for
  authenticated `/api/v1/*` routes). Per-operation `security` is set on every
  authenticated operation; public operations (`GET /v2/adapters`,
  `GET /v2/catalog`, `POST /v2/estimate`, `GET /api/v1/health`, `GET /health`,
  `GET /health/deep`, `GET /llms.txt`) declare no security requirement. API-key
  access is never claimed for `/v2/*`; V2 generation is JWT-only.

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
- V2 operations document the optional `X-Request-ID` request header, the
  `X-Request-ID` response header, and the structured error envelope schemas;
- the catalog response shapes, filters, known entries and public/no-auth
  behaviour are pinned by `tests/test_v2_catalog.py`;
- the v1 stubs stay truthful (`501`, `deprecated`, `x-not-implemented`);
- `GET /llms.txt` returns 200 `text/plain` with the truthful surface/auth summary.

## `GET /llms.txt`

Public plain-text markdown index (`text/plain`) summarizing the real API surfaces
and their authentication today, linking to `sdk/openapi.json`, `docs/API_v1.md`,
the SDK docs and the runtime interactive docs. Implemented in
`src/backend/llms_api.py` and included from `src/backend/app.py`.

## `GET /v2/catalog`

Public read-only model/workflow catalog for agent planning (no authentication,
no credits charged). It is derived from the single sources of truth rather than
a hand-maintained list:

- `adapters`: registered adapters with `supported_ops`, `input_types`,
  `output_type`, `compute`, `lora_format`, `constraints`, a typed `parameters`
  map (defaults/bounds derived from the constraints), `credit_cost_hint`
  (`adapter.cost()` for a default request, the same cost function
  `POST /v2/estimate` uses), `deprecated` status and `model_variants`
  (`MINIMAX_H3_VARIANTS` for the `minimax_h3` family);
- `loras`: curated metadata from `docs/lora_registry.yaml` merged with the
  runtime scanner's installed files (path/filename, display name, base-model
  family, modes, trigger words/mode/examples, recommended strength/range,
  source URL/Civitai id, creator, version, deprecation, NSFW flag where known,
  license where known, and inventory availability/quantization/size);
- `inventory`: the committed `docs/model_catalog.yaml` entries (availability,
  quantization, size, sources, notes, curated LoRA facts) when the file is
  readable at runtime;
- `request_schema`, `enums`, `retired_model_families`, `schema_version`,
  `filters` and `counts` describe the rest of the planning contract.

Optional query filters: `family` (case-insensitive, common spelling aliases
such as `ltx`/`ltx23` and `wan2.2`/`wan22` are matched across all sections) and
`role` (`all` default, `adapters`, `loras`, `inventory`; other sections are
returned empty and `counts` reflects the filtered response). An invalid `role`
is a `422`; an uninitialized V2 API is a `503`. The response is deterministic
(no timestamps) and never probes live ComfyUI/RunPod: file reads are cached by
mtime and the LoRA scan shares `lora_scanner`'s TTL cache. Absolute filesystem
paths are never exposed. Implementation: `src/backend/generation/catalog.py`,
exposed by `GET /v2/catalog` in `src/backend/generation/v2_api.py`.

## Request IDs

Every HTTP response carries an `X-Request-ID` header. A client may send its own
`X-Request-ID`; it is echoed only when it matches
`^[A-Za-z0-9._:-]{1,128}$` (letters, digits, `.`, `_`, `:`, `-`; 1–128 characters).
An absent, malformed or unsafe value is replaced with a generated 32-character
lowercase hex id. The resolved id is stored on `request.state.request_id` and is
returned on success and error responses alike, including unhandled 500s. CORS
already allows and exposes all headers (`src/backend/app.py`), so browsers can
read the response header without a configuration change.

The OpenAPI spec marks `X-Request-ID` as an optional request header and a
response header on the documented V2 operations (`POST /v2/generate`,
`GET /v2/adapters`, `GET /v2/catalog`, `POST /v2/estimate`).

## V2 error envelope

Error responses under `/v2/*` use a JSON envelope:

```json
{
  "detail": "V2 API not initialized",
  "request_id": "4f2c8f1a9c1b4d7e8a6f0b2c3d4e5f60",
  "code": "v2_not_initialized"
}
```

- `detail` is the unchanged FastAPI detail text. For 422 validation errors it
  remains FastAPI's validation error list, and for 402 insufficient-credits
  errors it remains the existing structured detail object.
- `request_id` always equals the `X-Request-ID` response header.
- `code` is a stable machine-readable error code.

| Status | `code` | Meaning |
| ------ | ------ | ------- |
| 400 | `invalid_request` | Invalid request: unknown adapter, no matching adapter, invalid controls or retired model family |
| 401 | `unauthorized` | Missing or invalid authentication credentials |
| 402 | `insufficient_credits` | Credit balance below the required amount |
| 403 | `forbidden` | Authenticated caller lacks access |
| 404 | `not_found` | Unknown route or resource under `/v2/*` |
| 405 | `method_not_allowed` | HTTP method not supported by the route |
| 409 | `conflict` | Request conflicts with current state (e.g. an active H3 sequence) |
| 413 | `payload_too_large` | Request body exceeds the RunPod request-size limit |
| 415 | `unsupported_media_type` | Unsupported request content type |
| 422 | `validation_error` | Request validation error (FastAPI error list preserved in `detail`) |
| 429 | `rate_limited` | Too many requests |
| 500 | `generation_failed` | V2 generation catch-all (`detail` is `"Internal generation error"`) |
| 500 | `internal_error` | Unhandled server exception (`detail` is the generic `"Internal server error"`; exception text is never leaked) |
| 502 | `bad_gateway` | Upstream service error |
| 503 | `v2_not_initialized` | V2 API not initialized (`detail` is `"V2 API not initialized"`) |
| 503 | `service_unavailable` | Other V2 503 (e.g. credit configuration missing) |
| other | `http_error` | Other 4xx status without a more specific code; other 5xx statuses map to `internal_error` |

Non-V2 routes (`/api/v1/*`, `/webhooks/*`, static/media routes and the rest of the
app) keep their existing error body shapes unchanged (for example
`{"detail": "..."}` or Starlette's plain-text 500); they only gain the
`X-Request-ID` response header. The middleware and exception handlers live in
`src/backend/request_ids.py` and are installed from `src/backend/app.py`.
