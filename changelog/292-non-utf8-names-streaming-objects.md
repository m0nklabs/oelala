### Fixed

- **Non-UTF-8 filenames survive the inventories.** Both `git ls-files` captures decoded stdout with
  `errors="replace"`, so a repository symlink whose name contains a non-UTF-8 byte became a path that
  does not exist; `lstat` silently skipped it and a link into the audited tree could read as clean.
  The captures now decode with `surrogateescape`, giving the filesystem the original bytes back, and
  a regression uses a symlink named with a `\xff` byte.
- **The object-store inventory streams.** `_scan_object_subtrees` materialised each directory with
  `sorted(path.iterdir())` before the `MAX_OBJECT_ENTRIES` check applied — a store with millions of
  loose objects would exhaust memory instead of reporting incomplete coverage. Listings now stream
  through `os.scandir` with one shared budget across queued and visited entries, and the budget note
  is emitted when it runs out.
