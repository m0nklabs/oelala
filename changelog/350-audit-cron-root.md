### Fixed
- `scripts/audit_legacy_references.py`: an explicit `--cron-dir` root must now be a directory or a regular file. FIFOs, sockets and device nodes are reported as NOT audited and make the audit exit 6 instead of passing as a clean `cron: []`; `scan_cron()` also emits a NOT-audited status note for any existing cron root that is neither a directory nor a regular file, covering default roots and direct calls (#350).

### Added
- Regression tests in `tests/test_audit_legacy_references_cron_root.py` covering `/dev/null`, a FIFO and a Unix socket root, plus regular-file and missing-root behavior.
