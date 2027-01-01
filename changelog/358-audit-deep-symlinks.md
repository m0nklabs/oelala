### Fixed
- `scripts/audit_legacy_references.py`: the repository pass now inventories every entry below a
  pointer directory (`POINTER_DIR_NAMES`: `.venv`, `venv`, `venvs`, `site-packages`, `.local`),
  so a symlink three or more levels deep (for example
  `.venv/lib/python3.x/site-packages/pkg/tools/link -> /srv/old/data`) is reported instead of
  letting the gate exit 0 while deleting the audited tree breaks it. The `git grep` and symlink
  passes still prune those vendor trees; plain files in the expanded listing are discarded by
  `_scan_repo_pointers()` without consuming the pointer budget, and pruned vendor directories
  (`REPO_VENDOR_DIR_NAMES`) stay excluded (#358).

### Added
- Regression tests in `tests/test_audit_legacy_references_repo_deep_links.py` covering deep
  file and directory symlinks inside repository pointer directories, nested pointer
  directories, unrelated deep files and symlinks, symlinks and files outside pointer
  directories with their line semantics, pruned vendor directories, the shared pointer-entry
  budget and dangling links (#358).
