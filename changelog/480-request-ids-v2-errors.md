### Added
- Request-ID middleware: every HTTP response now carries an `X-Request-ID` header. A safe inbound value matching `^[A-Za-z0-9._:-]{1,128}$` is echoed; absent, malformed or unsafe values are replaced with a generated `uuid4().hex` id. The resolved id is stored on `request.state.request_id` (`src/backend/request_ids.py`, installed from `src/backend/app.py`).
- Structured JSON error envelope for `/v2/*` responses: `detail` (unchanged human-readable content), `request_id` (equals the `X-Request-ID` response header) and a stable machine-readable `code`. Codes include `v2_not_initialized` (503), `payload_too_large` (413), `invalid_request` (400), `validation_error` (422), `generation_failed` (500 V2 generation catch-all) and `internal_error` (unhandled 500, generic detail with no exception text leaked). Non-V2 routes keep their existing error bodies and only gain the response header.
- `tests/test_request_ids_v2_errors.py`: CI-safe coverage for generated and echoed request ids, unsafe-id replacement, headers on `/health` and `/v2/*`, V2 400/413/422/503/500 envelopes (including an unhandled exception path), non-V2 501 error body isolation, and header/body `request_id` equality.

### Changed
- `sdk/openapi.json` documents `V2Error`, `V2ValidationError` and the request-id fields on `InsufficientCreditsError`; V2 operations declare the optional `X-Request-ID` request header and the `X-Request-ID` response header.
- `docs/API_CONTRACT.md` describes the request-ID header, the V2 error envelope and the stable error-code table.
