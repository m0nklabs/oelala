### Added

- `deploy/install-center.sh`: idempotent installer for the production layout. Safe by default —
  without `--apply` it prints the plan and changes nothing — and every step checks before acting
  (existing directories are reported, a clone with local changes is refused, `.env` is never
  overwritten). Flags: `--center`, `--repo`, `--branch`, `--venv`, `--skip-code`,
  `--skip-backend`, `--skip-frontend`.
- `docs/INSTALL.md`: the layout, prerequisites, the install steps, the GPU-venv migration (unlock →
  copy → repoint → verify → delete), the systemd wiring, a deploy runbook and a rollback procedure,
  plus a troubleshooting table.
- Seven tests pin the installer's contract: `bash -n` parses, `--help` documents every flag, an
  unknown option is a usage error, a dry run creates nothing, `--apply` creates exactly the six
  documented directories, a second run is idempotent, and a configured-but-missing virtualenv fails
  preflight instead of building a broken deployment.
