### Fixed
- API v1 stubs no longer charge credits without creating a job: `POST /api/v1/generate`, `GET /api/v1/jobs/{job_id}` and `GET /api/v1/jobs/{job_id}/download` now return HTTP 501 with a clear detail before any credit check/deduct (#456).
- Corrected the documented insufficient-credits HTTP status to 402 (was 403).
- Verified and documented the v1 base URL as `https://api.oelala.xyz` (backend host) across API docs and SDK README.

### Changed
- Removed skeleton TODOs, dead placeholders and unused imports from `src/backend/api_v1.py`; generation, job status and download are explicit 501 stubs while the `get_api_key_user` dependency, `/health` and `/credits` stay unchanged.
- Billing behaviour: API v1 generate requests no longer deduct credits; previously the stub deducted credits and returned a synthetic job ID without queueing work.
- Marked the three v1 stub operations as not implemented in `sdk/openapi.json` (`deprecated`, `x-not-implemented`, documented 401/501) while keeping it a valid OpenAPI 3.1 spec; removed the unused GenerateResponse/JobStatus schemas.
- Updated `docs/API_v1.md`, `docs/REST_API_v1_IMPLEMENTATION.md`, `docs/TODO_LIST.md` and `sdk/README.md` to stop presenting the v1 generation/job/download flow as working, and to point at the existing `sdk/python` and `sdk/javascript` SDKs as targeting unimplemented endpoints.
- Added OpenAPI path/route parity and 501 contract tests in `tests/test_api_v1.py`; stub tests assert `check_credits`/`deduct_credits` are never called while keeping 401, health and credits coverage.
