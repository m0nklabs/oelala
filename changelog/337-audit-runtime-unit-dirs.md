### Fixed
- `scripts/audit_legacy_references.py` (v1.1.48): `default_unit_dirs()` now includes existing `/run/user/<uid>/systemd/...` runtime unit directories (`systemd/user`, `systemd/user.control`, `systemd/transient`, `systemd/generator.early`, `systemd/generator`, `systemd/generator.late`) when `XDG_RUNTIME_DIR` is unset, so audits run as root/sudo/cron also scan logged-in users' transient and generator units whose `WorkingDirectory=`/`EnvironmentFile=` names the audited path. Only existing directories are returned, paths are deduplicated with the env-driven ones, and an explicit `--units-dir` keeps replacing the defaults (#337).

### Added
- Focused tests for the runtime unit-dir discovery: XDG_RUNTIME_DIR-unset `/run/user/*` discovery including a CLI scan, XDG-set behaviour, missing/empty runtime roots, and explicit `--units-dir` precedence.
