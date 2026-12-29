### Fixed

- Cloud (RunPod) job failures, cancellations, timeouts and expiries now refund the deducted credits: `GenerationRouter` reports the successfully deducted amount through a `track_cloud_credits_fn` hook, and the backend persists `credits_required` on the tracked job in `active_jobs` / `cloud_jobs.json` before dispatch returns so every refund path (including restored jobs) refunds exactly what was charged (issue #375, PR #376).
