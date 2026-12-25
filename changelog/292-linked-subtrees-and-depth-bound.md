### Fixed

- **A linked subtree below the refs.** `.git/refs/heads` linked to an external directory whose `main`
  entry links into the audited checkout left `_link_hits` with nothing, and the branch skipped its
  contents without saying so. A linked directory is reported as untraversed now, and a linked file is
  content-scanned too.
- **Silent truncation at the depth bound.** `_scan_tree` returned at the depth limit without recording
  incomplete coverage, so a ref link deeper than the bound in a valid branch namespace could read as a
  clean audit. The bound stays; reaching it now emits an incomplete-audit note.
