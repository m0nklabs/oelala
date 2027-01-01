### Fixed
- `scripts/audit_legacy_references.py`: an ancestor `--cron-dir` (for example `--cron-dir ~` with `--path ~/repo`) no longer walks into the audited tree itself. `scan_cron()` now excludes the audited path from its walk and skips a regular cron root that is the audited path, so the tree's own self-referencing files are not reported as live cron dependencies; normal cron files outside the tree are still reported (#356).

### Added
- Regression tests in `tests/test_audit_legacy_references_cron_root.py` covering an ancestor `--cron-dir`, a same-prefix sibling, a regular cron root that is the audited path and a symlinked ancestor root.
