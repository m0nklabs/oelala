### Fixed

- **Every hook candidate, not just the first.** For a relative `core.hooksPath` only `candidates[0]`
  received link and content inspection, so with two execution bases the second could be an external
  symlink into the tree — or hold a receive hook invoking it — while the first was clean.
- **Nested reference links.** `_scan_directory` calls `scan_file` on each entry, and that returns for a
  directory without descending, so a link below `.git/refs/heads` (for example `heads/main`) was never
  reached. The refs hierarchy is walked now.
