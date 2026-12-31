### Changed

- `scripts/report_model_usage.py`: linked directory trees are walked once per run. `_scan_linked_tree` returns the unique behind-the-links regular-file bytes and the symlinked-weight alias pairs in the same traversal, `_weight_inventory(..., aliases_out=...)` fills the alias map during its sizing pass, and `main`/`classify` reuse both instead of walking the linked trees a second time; JSON and human output are unchanged.
