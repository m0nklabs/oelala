### Fixed
- `scripts/audit_legacy_references.py` no longer loses literal hits in binary pointer files
  (`.pth`, `pyvenv.cfg`, `direct_url.json` outside pruned pointer directories): Git's
  `git grep -I` skips files containing a NUL byte, so `_scan_pointer_file()` now reports the
  literal match itself when Git classifies the file as binary.
