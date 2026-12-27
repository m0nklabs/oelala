### Fixed

- **The worktree-local index is inspected.** A surviving checkout whose `.git/index` (or a linked
  worktree's index) is symlinked into the audited tree read as clean: discovery prunes `.git` and
  `git ls-files`/`git grep` read the index without reporting where it lives. Deletion would remove
  the surviving checkout's index, staged state included.
- **Git pointer and marker files are read bounded.** `_git_dir` used `read_bytes()[:MAX_GITFILE_BYTES]`,
  which still reads the whole file first; a multi-gigabyte malformed `.git` pointer exhausted memory
  instead of reaching the bounded incomplete-audit report. `_common_git_dir` and
  `scan_git_common_dir`'s `commondir` reads went through the same bounded helper.
