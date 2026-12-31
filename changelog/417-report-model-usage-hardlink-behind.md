### Fixed
- `report_model_usage.py` now counts each inode once in the "behind the links" size, so hard links behind a linked directory no longer double-count the same weight (#417).
