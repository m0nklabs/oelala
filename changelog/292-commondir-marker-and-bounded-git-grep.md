### Fixed

- **The `commondir` marker of a linked worktree.** A worktree's `commondir` file could be a symlink
  into the audited checkout, or name a shared metadata directory inside it lexically, while the
  shared repository stayed elsewhere. Nothing read the marker, so deleting the tree broke the
  surviving worktree's shared-metadata pointer unnoticed. The marker's link chain and the resolved
  common-directory value are inspected now.
- **Unbounded `git grep`.** `capture_output=True` buffered every matching line of an ignored
  multi-gigabyte log before the timeout could fire. Repository files larger than `MAX_SCAN_BYTES`
  are excluded from the grep with an incomplete-audit note, the streams go to temporary files, and
  at most `MAX_GREP_OUTPUT` bytes of output are kept. Either bound emits a status note (exit 6).
