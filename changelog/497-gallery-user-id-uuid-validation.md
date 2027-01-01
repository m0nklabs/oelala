### Fixed
- `GET /api/gallery/users/{user_id}` now validates the `{user_id}` path parameter as a UUID before any Supabase call, returning a clean `404` (`User not found`) for malformed ids instead of a PostgREST `22P02` error and a logged 500 traceback.
- Valid UUID user ids (including uppercase forms) are canonicalized before filtering `published_media.user_id`.

### Added
- `validate_user_id` FastAPI dependency sharing the UUID validation helper with `validate_media_id`, plus regression tests in `tests/test_gallery_api_media_id.py` covering malformed user ids (including the `/api/gallery/users/file` route-order path), valid-UUID user listings and UUID canonicalization.
