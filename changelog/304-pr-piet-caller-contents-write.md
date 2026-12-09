### Changed

- The PR-Piet caller in this repository raises its workflow ceiling from `contents: read` to
  `contents: write`. It changes nothing on its own: every job in the reusable workflow declares its
  own `permissions:`, and they all stay on `contents: read`, so the effective permissions are
  unchanged today.
- It is needed for the narrow thread-resolution job built in `m0nklabs/pr-piet#22`, which runs in its
  own job, receives only thread IDs, runs no model and reads no pull-request code. Raising the caller
  ceiling to `write` while the job that needs it requests `write` is the only way that job can resolve
  superseded review threads; without it GitHub fails the whole workflow **at load**
  (`startup_failure`), measured by the stack's owner in `pr-piet-test` with two callers differing in
  exactly this line.
- Deliberately **not** done: giving `contents: write` to `review_tier1`/`review_tier2`. Those jobs
  handle untrusted pull-request content with a model credential and must not be able to write to the
  repository, so the permission belongs to a job that sees neither.
- Operator decision 2026-12-09: the narrow design is chosen, and this ceiling raise lands **before**
  the workflow that needs it, because the reverse order breaks the caller instead of merely deferring
  the fix.
