### Fixed

- `EnvironmentFile=` and `Exec*` content scans carry the audited `home_root` into `scan_file`,
  so a `~`/`$HOME` reference inside a scanned environment file or script resolves against the
  audited home instead of the process `$HOME`.
- `_ancestor_pids()` reads `/proc/<pid>/stat` with `errors="replace"`, so a non-UTF-8 process
  name can no longer abort the audit at import time.
- Unit glob patterns collapse doubled leading slashes before splitting, so a doubled-slash
  glob such as `PathExistsGlob=//opt/act*/data` is expanded instead of dropped silently.
