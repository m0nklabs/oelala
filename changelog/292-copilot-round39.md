### Fixed

- `commondir` paths keep their components (`/opt/alias/../shared` traverses the symlink before
  `..`); `_common_git_dir` and `scan_git_common_dir` pass the preserved path to link inspection
  and use `os.path.abspath()` only for an additional textual comparison.
- Systemd condition/assert directives strip both the `!` and `|` trigger prefixes before path
  inspection, so `ConditionPathExists=|/opt/active` is not discarded.
- Repeated sandbox prefixes are all removed (`ReadWritePaths=-+/opt/active`), not just the first.
- User crontab commands are inspected: absolute command paths are link-checked (with shell
  assignment/option values) and referenced executable scripts are content-scanned like
  `ExecStart` paths, so `/opt/active/run.sh` and external cron scripts cannot hide a dependency.
