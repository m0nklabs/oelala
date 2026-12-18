### Fixed

- A missing or scheme-less `SUPABASE_URL` no longer surfaces as
  `500 Internal generation error`. `CreditManager` validates the base URL once (skipped when
  `CREDITS_ENABLED=0`) and raises `CreditConfigurationError`; `/v2/generate`, the v1 compatibility
  dispatch, `/api/v1/generate` via `check_credits`, `/api/credits`, `/api/credits/estimate` and
  `/api/v1/credits` map it to `503` with `configuration missing: SUPABASE_URL` (or
  `configuration invalid: SUPABASE_URL (must be an http(s) URL)` for a value without an http(s)
  scheme).
- Malformed `SUPABASE_URL` values that make `urlparse()` or the port validation raise
  `ValueError` (`https://[broken`, `https://example.invalid:notaport`) are converted to the same
  503 configuration error instead of an uncaught exception.
