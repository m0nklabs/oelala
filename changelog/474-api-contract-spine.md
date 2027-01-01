### Added
- Real V2 generation surface in `sdk/openapi.json`: `POST /v2/generate`, `GET /v2/adapters` and `POST /v2/estimate`, with schemas derived from `src/backend/generation/types.py` (`GenerationRequest`, `GenerationResult`, `AdapterConstraints`, `AdapterInfo`, `EstimateResponse`) and truthful documented error responses.
- Extended the existing `components.securitySchemes` (`HTTPBearer`, `APIKeyHeader`) with truthful descriptions (`bearerFormat: JWT`; `X-API-Key` is not accepted on `/v2/*` or `/webhooks/*`) and per-operation `security` for the new V2 operations: V2 generation and webhooks use JWT only, `/api/v1/*` uses API keys, and public operations declare no security requirement. API-key access is not claimed for `/v2/*`.
- `GET /llms.txt` (public, `text/plain` markdown) agent index describing the runtime API surfaces, current authentication and links to the OpenAPI spec and docs.
- Contract-parity test `tests/test_api_contract_openapi.py` asserting every documented operation resolves to a real FastAPI route, the required agent surface is present, security schemes and per-operation auth are truthful, every operation has an `operationId` and non-empty responses, `$ref`s resolve, V2 schemas track the Pydantic models, and `/llms.txt` behaves correctly.

### Changed
- `sdk/openapi.json` now documents the V2 generation core, adds truthful 401/404/500/503 responses for webhook and v1/V2 operations (plus 402/413 on `POST /v2/generate`), and keeps the API v1 stubs marked `deprecated` + `x-not-implemented` with HTTP 501.
- Wired the `/llms.txt` router into `src/backend/app.py` and added `docs/API_CONTRACT.md`.
