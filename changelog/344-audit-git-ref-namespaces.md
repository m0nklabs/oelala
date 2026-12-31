### Fixed
- `scripts/audit_legacy_references.py`: `scan_git_refs()` no longer applies the `SKIP_DIR_NAMES` vendor prune to the `.git/refs` walk, so a symlinked loose ref inside a branch namespace that shares a vendor name (`refs/heads/build/...`, `models/...`, `dist/...`, `checkpoints/...`) is reported as a reference instead of being counted as a policy-pruned directory. Ordinary checkout/home tree walks and hook-directory walks keep the vendor prune (#344).

### Added
- Regression tests in `tests/test_audit_legacy_references_git_refs.py` covering symlinked refs under vendor-named namespaces, the CLI exit code and report, linked ref namespace directories, the preserved default prune behavior, and the `prune=False` opt-out.
