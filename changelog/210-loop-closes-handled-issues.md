### Changed

- The loop closes issues whose verdict is done, refuted or no longer reproducible after posting
  the evidence comment (`completed`, or `not planned` for refuted/not reproducible work).
  Actionable issues, issues needing a decision, and issues covered only by an unmerged PR stay
  open.
