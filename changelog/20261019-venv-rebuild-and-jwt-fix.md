### Fixed
- Backend JWT authentication rejected every authenticated request after the
  GPU venv was rebuilt (`ES256 requires 'cryptography' to be installed.`
  — the JWKS/Supabase token path silently failed and, with the unverified
  fallback disabled, all requests were 401'd). `cryptography` is now installed
  and tokens verify again via JWKS (`JWT verified via JWKS` in the log).
- `requirements.txt` never listed the backend web/API deps (fastapi,
  uvicorn[standard], python-dotenv, python-multipart, sentry-sdk, cachetools,
  PyJWT, cryptography, diffusers) — they existed only in the old venv, so a
  rebuild from the pins produced a backend that could not start (missing
  uvicorn). All are pinned now; the venv rebuild is reproducible from this one
  file.
- Stale header comment in `requirements.txt` (claimed torch 2.9.1/cu128;
  actual pin is torch 2.14.0 from PyPI with its bundled CUDA 13.0 runtime —
  the cu128 index has no 2.14 release).

### Fixed (follow-up)
- Full non-GPU pytest suite now passes completely (664 passed, 8 skipped; was
  89 failing right after the venv rebuild and 9 before that):
  - `pytest-asyncio` was missing from the venv (needed by `asyncio_mode=auto`
    in pytest.ini) — every async test failed; now installed and pinned.
  - `router.dispatch` crashed with `AttributeError: 'NoneType' object has no
    attribute 'id'` when called without an authenticated user (regression from
    commit fda24f6, caught by the v2 API tests). `user_id` is now only stamped
    when a user is present.
  - `tests/test_wan22_route_cleanup.py` was written against old FastAPI
    internals (`route.path`); FastAPI >= 0.147 wraps included routers in an
    `_IncludedRouter` without `.path`. The route assertions now flatten both
    shapes.
  - `tests/test_storage_client.py` presigned tests were not hermetic: with a
    dotenv-loading module run before them, the public MinIO endpoint env vars
    leak in and the tests hit real storage (`storage.oelala.xyz`). The public
    client is now neutralized in the test setup.
  - `tests/test_api_v1.py` installed the credits mock only via the factory
    patch; when another module had already created the real manager singleton
    the endpoint used it and made real Supabase calls (order-dependent 500s).
    The mock is now seeded into the `credits._credit_manager` singleton slot.
- No new ruff findings in touched files (error counts identical to HEAD;
  ~1851 pre-existing repo-wide findings left as-is).
