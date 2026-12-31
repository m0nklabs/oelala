### Fixed
- `scripts/audit_legacy_references.py`: `_line_containing()` now returns 0 instead of falling
  back to line 1 when the extracted value is not literally present on any line. A percent-encoded
  `direct_url.json` URL (decoded to the audited path) is reported with an unknown line (`line: 0`
  in JSON, `path:0` in text) instead of misattributing the hit to line 1 (#357).

### Added
- Regression tests in `tests/test_audit_legacy_references.py` pin the unknown-line report for a
  percent-encoded pretty-printed `direct_url.json` (helper, pointer scan, and CLI text + JSON
  output) and the normal path where the value is found on its real line (#357).
