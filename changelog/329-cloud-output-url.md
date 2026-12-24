### Fixed
- Cloud (RunPod) completions now advertise the durable authenticated `/user/media/{media_type}/{filename}` URL after uploading the output to user storage, instead of the `/media/generated/cloud-*` staging path that completion deletes.
- The `job_complete` WebSocket payload carries the same reachable output URL as the stored job result.
- Cloud completion keeps the staging copy when no stable user-media URL can be derived, and no longer fails the job when signed-URL generation errors.
- The legacy sync upload fallback now returns the full `users/{user_id}/{media_type}/{filename}` storage path from `on_job_complete_async`; `"url"` now prefers the durable output URL over the expiring signed URL.
