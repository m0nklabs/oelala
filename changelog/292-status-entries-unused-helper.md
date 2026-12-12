### Fixed

- `scripts/audit_legacy_references.py` carried an unused `_UNAUDITED()` helper, the only status-entry
  factory that did not set `"status": True`. Nothing called it, so it changed no behaviour today —
  but it was a loaded gun: if it were ever wired in, its entries would have counted as references and
  driven exit 1 ("references found — do NOT delete the path yet") for an audit that found nothing.
  Removed rather than repaired, because the live status entries all set the flag.
- A regression test now pins the property the removal protects: a home containing a pruned
  `SKIP_DIR_NAMES` directory and zero real references returns **exit 6** with `total: 0`, not exit 1.
