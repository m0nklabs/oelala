### Added
- Local V2 generation jobs now emit signed webhook lifecycle events through the existing `webhook_service` helpers: `job.queued` after a successful local `/v2/generate` dispatch, and `job.completed` / `job.failed` once when `_resolve_local_job_result` reaches a terminal state.
- A process-local `claim_job_event` guard prevents duplicate `job.queued` / `job.completed` / `job.failed` emissions across repeated status polls and the background local job poller; claims are retained for the job's resolvable lifetime and released when its result cache is discarded.

### Changed
- Legacy non-V2 jobs (entries without `source: "v2"` tracking, e.g. post-process jobs) do not emit webhook events.
- Cloud/RunPod terminal webhook emission remains out of scope for this local-only slice and is a documented follow-up; webhook CRUD stays JWT-authenticated with no auth, migration or dependency changes.
