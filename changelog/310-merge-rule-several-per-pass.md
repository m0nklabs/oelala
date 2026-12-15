### Changed

- **§4.2 allows more than one merge per pass**, each one still a deliberate act: the pass reads that
  PR's latest activity, re-verifies it on the current base, and records its own anchor in the merge
  comment. Landing several without that per-PR verification remains the sweep the section forbids.
  The shared charter carries the same wording (operator decision 2026-12-15).
