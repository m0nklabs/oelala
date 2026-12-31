### Fixed
- `scripts/audit_legacy_references.py`: `scan_repos()` now runs `git grep -z` and parses the
  NUL-separated `path\0lineno\0match` records, so a tracked repository path containing a colon
  (`notes:old.md`, `dir:with:colons/ref:old.md`) is reported at its real file and line instead of
  being split at the wrong colon (`notes`, line 0) with truncated match text (#345).
  `_run_git_grep()` decodes stdout with `surrogateescape` because `-z` prints paths verbatim,
  keeping non-UTF-8 filenames intact for the filesystem.

### Added
- Regression test in `tests/test_audit_legacy_references.py` covering colon-containing file and
  directory names, a `:<digits>:` path segment, a newline in a tracked path, a non-UTF-8
  colon-containing filename, CRLF line endings, line numbers and full match text, plus the CLI's
  text and JSON output for that non-UTF-8 colon path.
