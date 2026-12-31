### Fixed
- `scripts/audit_legacy_references.py` no longer loses literal hits in binary pointer files
  (`.pth`, `pyvenv.cfg`, `direct_url.json` outside pruned pointer directories) skipped by
  `git grep -I`: the pointer pass reports the literal match itself when Git classifies the file
  as binary via a NUL byte or a `diff`/`binary` attribute (including a userdiff driver with
  `diff.<driver>.binary=true`).
