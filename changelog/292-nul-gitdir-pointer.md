### Fixed

- `audit_legacy_references.py` no longer crashes with a `ValueError` traceback when a `.git`
  pointer's `gitdir` value or a linked worktree's `.git/commondir` file contains an embedded NUL
  byte. `_git_dir()` treats a NUL-containing pointer as absent and `_common_git_dir()` falls back
  to the worktree gitdir, so the existing `scan_git_pointer` / `scan_git_common_dir` paths report
  the metadata as `NOT audited` and the CLI exits 6 instead of dying before `--json` output.
- `scan_alternates()` and the include-following branch of `scan_git_config()` now catch `ValueError`
  from `Path.resolve()` when `objects/info/alternates` or a git `include.path` contains an embedded
  NUL byte, recording a `NOT audited` status note (exit 6) instead of crashing the CLI.
