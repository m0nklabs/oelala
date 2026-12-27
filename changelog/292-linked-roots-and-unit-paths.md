### Fixed
- Legacy-reference audit 1.0.3 inspects directory-root symlinks before resolving/excluding the checkout, so linked home and cron roots cannot conceal dependencies.
- Cover documented systemd system/user load paths (vendor, local, control, attached, transient and generator locations), plus environment-selected XDG and SYSTEMD_UNIT_PATH locations. Explicit `--units-dir` still replaces default discovery.
- Isolate the pruning-note regression from missing roots/crontab and require its specific status entry; mutation-check root-link inspection, unit-path coverage and the pruning note.
