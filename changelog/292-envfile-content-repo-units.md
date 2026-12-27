### Fixed

- **Referenced `EnvironmentFile=` contents are scanned.** An external environment file whose
  content names the audited tree (outside `--home`/`--repos-root`) was only link-checked, not
  read, so clean roots exited 0. Each resolved environment file is content-scanned once with the
  existing bounded read and status notes; a resolution failure or symlink loop marks the audit
  incomplete instead of silently dropping it.
- **`EnvironmentFile=` globs are expanded.** A pattern such as `/opt/env*/app.env` was inspected
  as the literal `*` path; it is now expanded under the shared `MAX_GLOB_ENTRIES` budget and every
  match is link-inspected and content-scanned, with the usual incomplete-expansion note.
- **Tracked regular unit and drop-in files get semantic scanning.** `git grep` only searches the
  literal needle and the repository inventory previously called `scan_file` only for symlinks, so
  a tracked `deploy/app.service` (or `app.service.d/override.conf`) with
  `WorkingDirectory=/srv/old\x2dcheckout` was missed when only the repository root reached it.
