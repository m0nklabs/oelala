### Fixed

- The preflight ancestor walk spun forever when `--center` was a *relative* path from a
  directory that is not a checkout: `dirname .` returns `.`, so the loop never advanced. The
  path is normalised to absolute first and the walk has a hard stop.
- The four safety guarantees (a center inside a checkout is refused, a missing option value is a
  usage error, a dirty clone is never reset, `.env` is never overwritten) now have tests of their
  own.
- On an existing clone, `--branch` is now actually switched to before the fast-forward; it used to
  be passed to `git pull` and a clean feature-branch clone stayed checked out while the run
  reported success. Fetch, switch/create the branch and `merge --ff-only` the remote branch.
- `--center` containing `..` components is refused in preflight. A missing prefix before `..` used
  to hide a checkout from the textual ancestor walk, and `mkdir -p` then created the layout inside
  it.
- The backend and frontend steps check for an actual checkout (`${APP_DIR}/.git`), not just a
  directory, so `--skip-code --apply` on a fresh center skips both instead of invoking npm/pip in
  an empty `oelala-prd`.
- `docs/INSTALL.md`: step 3 builds a fresh virtualenv at its final path instead of copying the
  shared one (a copied `bin/pip` keeps absolute paths to the original environment); the restart
  block chains the backend health check to the frontend restart with `&&`.
- A clone with local changes now stops the installer (exit 4) before the backend/frontend steps;
  it used to warn and return success, letting `pip`/`npm` run inside the refused checkout.
- The deploy and rollback blocks in `docs/INSTALL.md` start with `set -euo pipefail`, and the
  rollback's npm commands are separate lines; a failed pull, install or build stops before any
  restart command.
- The dirty-clone inspection runs `git status --porcelain` with `GIT_OPTIONAL_LOCKS=0`, so a dry
  run on an existing clone no longer refreshes and rewrites `.git/index` when only an mtime changed.
- `docs/INSTALL.md` now requires `systemctl daemon-reload` (`--user` for user units) after editing
  a unit and before restarting, and the deploy runbook reloads before its restart sequence; a
  restart without the reload would keep running the cached unit definition.

### Added

- `deploy/install-center.sh`: idempotent installer for the production layout. Safe by default —
  without `--apply` it prints the plan and changes nothing — and every step checks before acting
  (existing directories are reported, a clone with local changes is refused, `.env` is never
  overwritten). Flags: `--center`, `--repo`, `--branch`, `--venv`, `--skip-code`,
  `--skip-backend`, `--skip-frontend`.
- `docs/INSTALL.md`: the layout, prerequisites, the install steps, the GPU-venv migration (unlock →
  copy → repoint → verify → delete), the systemd wiring, a deploy runbook and a rollback procedure,
  plus a troubleshooting table.
- 17 tests pin the installer's contract: `bash -n` parses, `--help` documents every flag, an
  unknown option is a usage error, a dry run creates nothing, `--apply` creates exactly the six
  documented directories, a second run is idempotent, and a configured-but-missing virtualenv fails
  preflight instead of building a broken deployment.
