### Fixed
- `scripts/audit_legacy_references.py`: legacy `.egg-link` editable-install pointers are now
  inspected like other pointer files (`_is_pointer_filename()` accepts the suffix and the
  repository pointer inventory asks git for `*.egg-link`), so a pruned venv
  `site-packages/<project>.egg-link` naming the audited tree is reported instead of letting the
  gate exit 0. The first line is treated as a path value in `_pointer_path_values()` with the
  file's directory as its base, giving tilde, relative-path and symlink coverage; later lines
  remain literal-scan only (#353).

### Added
- Regression tests in `tests/test_audit_legacy_references_egg_link.py` for venv/pruned-tree
  `.egg-link` pointers, relative, tilde and symlink first lines, CRLF/empty/multi-line edge cases,
  non-pointer files mentioning `.egg-link`, and deep repository pointer inventory and budget
  behavior (#353).
