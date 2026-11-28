### Fixed
- **Delete left orphan metadata.** `DELETE /user/media/{type}/{filename}` removed
  the MinIO object but not its Supabase `user_media` row, so deleted media kept
  resurfacing in every list built from Supabase and kept counting against the
  user's storage quota. The endpoint now also deletes the matching row via the
  new `MediaService.delete_media_record_by_path(user_id, storage_path)`.
- **Duplicate-save spam on upload retry.** A cloud job's completion upload that
  failed one step re-ran every poll cycle, and every cycle generated a fresh
  wall-clock storage path — during the 2026-10-23 storage outage one 1.5 MB
  video produced 299 MinIO objects and 299 `user_media` rows. Uploads are now
  idempotent:
  - `MediaService.upload(idempotency_key=...)` derives a deterministic storage
    path (no wall clock) and inserts with
    `on_conflict=user_id,storage_path` + `Prefer:
    resolution=ignore-duplicates`, so a retry overwrites the same object and
    row (the `(user_id, storage_path)` unique constraint already exists).
  - The cloud staging filename in `app.py` is prompt-ID-derived instead of
    timestamped, and `on_job_complete_async` passes the prompt ID as the
    idempotency key.
- **One-off reconciliation:** the 299 orphan rows for the affected user were
  deleted after verifying each referenced object's absence in MinIO (the
  object side had already been emptied by the user's manual deletes).
- Tests: `TestIdempotentUpload` in `tests/test_media_service.py` covers the
  deterministic path, the ignore-duplicates insert headers,
  `delete_media_record_by_path` and the no-Supabase no-op. 62 tests pass.
- **Legacy delete reported false success on pathed keys.** `delete_comfyui_media`
  ran `_safe_filename` (basename-only) over the delete request, so a list item
  whose filename is a full object key ("cloud-minimaxh3/file.mp4" — the shape
  the `/api/media/unified` generated section sends) was searched under its
  flat basename in the wrong buckets; MinIO's `remove_object` treats a missing
  key as success, so the endpoint answered "deleted" while the media stayed
  visible (observed: 149 retry-loop staging copies undeletable for hours).
  The endpoint now deletes via `_delete_bucket_candidates` (pathed key first,
  flat basename fallback, both validated) and only claims deletion for keys
  that actually exist (`storage.exists` gate); the orphaned 149 staging copies
  in `oelala-generated` were removed directly. Tests:
  `test_delete_bucket_candidates_*` in `tests/test_app_security_helpers.py`.
  Note: `StorageClient.list` must be called with LOGICAL bucket names
  ("generated", "comfyui-local") — physical names misfire in key resolution.

### Related finding (not fixed here)
- `gallery_api` has failed to create its Supabase client since 2026-10-22
  22:49 ("cannot import name `create_client` from `supabase`") — pre-existing
  dependency drift in the GPU venv, unrelated to this change; the public
  gallery's Supabase sync degrades. Needs its own task.
