### Fixed
- Gallery API routes now validate the `{media_id}` path parameter as a UUID before any Supabase call, returning a clean `404` (`Media not found`) for malformed ids instead of a PostgREST `22P02` error and a logged 500 traceback. Covers `GET /api/gallery/{media_id}`, `GET /{media_id}/workflow`, `GET /{media_id}/file`, `POST /{media_id}/like` and `DELETE /{media_id}`; `GET /api/gallery/publish` no longer 500s.
- Valid UUID media ids (including uppercase forms) are canonicalized before filtering `published_media.id`.

### Added
- `tests/test_gallery_api_media_id.py`: regression tests for malformed media ids on every `{media_id}` endpoint (404, no Supabase call, no error log), the `GET /api/gallery/publish` scanner path, and valid-UUID fetch/like/unpublish flows.
