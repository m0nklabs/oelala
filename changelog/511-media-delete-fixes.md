### Fixed
- **Deleting user media left the `user_media` row behind.**
  `DELETE /user/media/{media_type}/{filename}` removed the MinIO object but
  not its Supabase metadata row, so deleted media kept resurfacing in
  Supabase-backed lists and counting against the storage quota. The endpoint
  now also deletes the matching row via the new
  `MediaService.delete_media_record_by_path(user_id, storage_path)` (exact
  path with PostgREST-safe quoting; a no-op when Supabase is not configured).
  A row-delete failure is logged as a warning and does not fail the request.
- **Legacy delete reported false success on pathed keys.**
  `DELETE /delete-comfyui-media` reduced requests to a flat basename and
  called `storage.delete` without an existence check; MinIO treats removing a
  missing key as success, so pathed keys such as
  `cloud-minimaxh3/file.mp4` (the shape `/api/media/unified` sends) were
  reported deleted while the object stayed in place. The endpoint now tries
  the validated pathed key first, falls back to the flat basename, checks
  `storage.exists` before deleting, reports only the candidate actually
  deleted, and keeps the local ComfyUI output fallback for flat names.
- Tests: `delete_media_record_by_path` (found, zero rows, failed request,
  Supabase absent, reserved-character quoting) and the
  pathed-key/flat-basename/missing-key/local-fallback delete behaviors.
