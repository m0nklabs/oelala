### Fixed

- **`..` after a symlinked component is traversed, not normalised away.** `_link_chain` applied
  `os.path.normpath` to a symlink target before walking it, so `alias/../external.service` lost the
  `alias` hop (whose target can live in the audited tree) and the final resolve outside the tree
  read clean. Target components — `..` included — are pushed onto the walk now.
- **Oversized targets keep their dependency hit.** `scan_file` returned only the oversized note,
  discarding the `_link_hits` finding recorded just before it: a unit symlink into the tree with a
  target above `MAX_SCAN_BYTES` gave exit 6 with zero references instead of exit 1. Every
  incomplete-audit return in `scan_file` keeps the accumulated hits now.
