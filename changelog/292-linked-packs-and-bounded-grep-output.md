### Fixed

- **The pack directory of the object store.** `.git/objects/pack` linked into the audited checkout —
  or one of its entries linked there — removed the repository's packed objects on deletion, and only
  the object-store root and `info/alternates` were inspected. The pack directory and its entries are
  judged now.
- **Unbounded spooling of `git grep` output.** The previous bound spooled the entire output to
  temporary files before checking its size, so gigabytes of small matching files could fill the
  temporary filesystem (or tmpfs memory). The child's streams are drained while it runs and it is
  killed the moment the cap is crossed.
