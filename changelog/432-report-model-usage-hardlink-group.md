### Fixed

- `scripts/report_model_usage.py`: unreferenced hard-linked weights no longer credit the whole inode's reclaimable bytes to the first scanned path. Hard-linked entries expose `nlink` and `shared_with`, report `reclaimable: 0` while a sibling link survives, and the human summary lists the whole link group on one line (`freed only when all N links are removed`) instead of presenting one path as reclaimable; `bytes["none"]` / `total_bytes` keep counting the inode once.
