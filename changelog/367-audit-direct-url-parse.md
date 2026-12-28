### Fixed
- `scripts/audit_legacy_references.py` now reports `ValueError`/`TypeError` parse failures from `direct_url.json` as `NOT audited` (exit 6) instead of swallowing them, while preserving `RecursionError` handling and raw literal scanning.
