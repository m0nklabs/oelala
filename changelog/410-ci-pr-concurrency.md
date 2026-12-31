### Changed

- CI: PR-triggered workflows now use per-ref concurrency groups (`${{ github.workflow }}-${{ github.event_name }}-${{ github.ref }}-${{ github.event_name == 'pull_request' && 'pr' || github.run_id }}`) with `cancel-in-progress` for `pull_request` events only, so superseded PR runs are cancelled while main-branch pushes, schedules, manual dispatches and review-triggered runs get unique per-run groups and never cancel each other (#407).
