### Changed

- CI: PR-triggered workflows now use per-ref concurrency groups (`${{ github.workflow }}-${{ github.event_name }}-${{ github.ref }}`) with `cancel-in-progress` for `pull_request` events only, so superseded PR runs are cancelled while main-branch pushes, schedules and manual dispatches are never cancelled (#407).
