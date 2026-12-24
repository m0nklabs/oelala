### Fixed
- `MediaService.upload()` now accepts the `idempotency_key` used by `ComfyUIClient.on_job_complete_async()`. With the key the storage path is deterministic and an existing metadata row is reused, so a retried cloud-result upload overwrites the same object instead of failing with `unexpected keyword argument` and spawning timestamped duplicates.
