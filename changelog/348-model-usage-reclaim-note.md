### Fixed

- `scripts/report_model_usage.py`: the human summary now shows the unreferenced-entry reclaim note only when `reclaimable` is below the entry's allocated bytes, instead of on every entry whose logical size differs from its allocated blocks.
- Human-summary sizes below 1 GiB now render in MB instead of `0.0 GB`; JSON byte counts and totals are unchanged.
