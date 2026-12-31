### Changed
- `scripts/audit_legacy_references.py`: cache the tuple needle expansion used by `_matches()` on the effective home roots, so scanning a large tree no longer rebuilds and re-deduplicates the spelling list for every line (#433).
