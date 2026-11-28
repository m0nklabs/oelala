### Fixed

- The preflight ancestor walk spun forever when `--center` was a *relative* path from a
  directory that is not a checkout: `dirname .` returns `.`, so the loop never advanced. The
  path is normalised to absolute first and the walk has a hard stop.
- The four safety guarantees (a center inside a checkout is refused, a missing option value is a
  usage error, a dirty clone is never reset, `.env` is never overwritten) now have tests of their
  own; the changelog previously listed only seven while the suite has thirteen.

### Added

- `deploy/install-center.sh`: idempotent installer for the production layout. Safe by default —
  without `--apply` it prints the plan and changes nothing — and every step checks before acting
  (existing directories are reported, a clone with local changes is refused, `.env` is never
  overwritten). Flags: `--center`, `--repo`, `--branch`, `--venv`, `--skip-code`,
  `--skip-backend`, `--skip-frontend`.
- `docs/INSTALL.md`: the layout, prerequisites, the install steps, the GPU-venv migration (unlock →
  copy → repoint → verify → delete), the systemd wiring, a deploy runbook and a rollback procedure,
  plus a troubleshooting table.
- Fourteen tests pin the installer's contract: `bash -n` parses, `--help` documents every flag, an
  unknown option is a usage error, a dry run creates nothing, `--apply` creates exactly the six
  documented directories, a second run is idempotent, and a configured-but-missing virtualenv fails
  preflight instead of building a broken deployment.
