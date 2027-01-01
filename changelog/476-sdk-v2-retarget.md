### Added
- Python SDK (sync + async): optional Supabase JWT bearer credential (`access_token`, sent as `Authorization: Bearer <token>`) and typed V2 methods `v2_generate` (`POST /v2/generate`), `v2_estimate` (`POST /v2/estimate`) and `v2_adapters` (`GET /v2/adapters`), with typed dataclass models mirroring the runtime `GenerationRequest`, `GenerationResult`, `AdapterConstraints`, adapter metadata and estimate responses (plus exported `V2Operation`/`V2MediaType`/`V2ComputeTarget`/`V2LoraFormat` types).
- JavaScript/TypeScript SDK: `accessToken` client config and typed `v2Generate`, `v2Estimate`, `v2Adapters` methods with exported `V2GenerationRequest`, `V2GenerationResult`, `V2AdapterConstraints`, `V2AdapterInfo`, `V2AdaptersResponse`, `V2EstimateResponse`, `V2LoraStackItem` and union types.
- `tests/test_sdk_v2_client.py`: offline `httpx.MockTransport` unit tests for the sync and async clients covering V2 paths/methods, `Authorization: Bearer` vs `X-API-Key` header separation, JSON body serialization, response parsing, error mapping and the missing-bearer-token error.
- `sdk/examples/v2_quickstart.py`: runnable V2 estimate → generate → adapters example using `OELALA_ACCESS_TOKEN`.

### Changed
- Calling a V2 method on a Python/JS client built without a bearer token now raises `AuthenticationError` with an explicit message; API keys never substitute for the V2 bearer token. `get_credits` keeps using `X-API-Key`.
- `api_key`/`apiKey` is optional when `access_token`/`accessToken` is supplied (at least one credential is still required); both credentials may be configured on one client.
- Legacy v1 SDK methods (`generate`, `get_job`, `wait_for_job`, `download` and their JS equivalents) are kept for compatibility and their docstrings now state they call the HTTP 501 stub endpoints and never charge credits.
- `sdk/python/README.md`, `sdk/javascript/README.md` and `sdk/examples/discord_bot.py` now document V2 bearer-token usage truthfully: `oelala_` API keys cover only `/api/v1/credits` + `/api/v1/health`, API-key auth on V2 is not available yet (epic #317 S3), and there is no `/v2/jobs` resource.
