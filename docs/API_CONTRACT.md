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
- V2 operations document the optional `X-Request-ID` request header, the
  `X-Request-ID` response header, and the structured error envelope schemas;
- the v1 stubs stay truthful (`501`, `deprecated`, `x-not-implemented`);
- `GET /llms.txt` returns 200 `text/plain` with the truthful surface/auth summary.

## `GET /llms.txt`

Public plain-text markdown index (`text/plain`) summarizing the real API surfaces
and their authentication today, linking to `sdk/openapi.json`, `docs/API_v1.md`,
the SDK docs and the runtime interactive docs. Implemented in
`src/backend/llms_api.py` and included from `src/backend/app.py`.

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
`GET /v2/adapters`, `POST /v2/estimate`).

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
