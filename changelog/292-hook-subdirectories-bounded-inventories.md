### Fixed

- **Hook helper subdirectories are inspected.** A configured hooks directory outside the scan roots
  can invoke a relative helper in a subdirectory whose contents reference the old checkout; the
  directory entry was passed to `scan_file`, which returns without looking inside, so the subtree
  read as clean. `_scan_directory` now walks subdirectories through `_scan_tree` (bounded depth,
  links at every level, linked directories reported as untraversed). Default hooks use the same
  helper and get the same coverage.
- **Both `git ls-files` inventories are bounded.** A checkout with millions of ignored files filled
  memory with the whole filename list and duplicated it through `split`/`set`. Both inventories now
  run through the bounded capture (`MAX_INVENTORY_OUTPUT`), drop a trailing partial path on
  truncation, and record the truncation as incomplete coverage instead of silently trusting a
  partial list.
