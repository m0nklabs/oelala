### Fixed

- **Blank explicit roots are rejected.** `--proc-root ""`, `--units-dir ""` and `--cron-dir ""` were
  treated as the current directory (`Path("")` is `.`) instead of an unscanned root, so a clean cwd
  could produce exit 0. Blank entries now produce the missing-root note and exit 6 for all five
  root flags.
- **Bare repositories are inspected.** A `git clone --mirror`/`--reference` copy has no `.git` entry
  and was never discovered, so its `objects/info/alternates`, config, hooks and refs were audited
  nowhere. `HEAD` + `objects` + `refs` now identifies a bare repository, `_git_dir` returns the bare
  directory, and the worktree-only `git grep`/`git ls-files` passes are skipped for it.
- **Policy pruning is separated from unscanned roots.** `SKIP_DIR_NAMES`/`REPO_SEARCH_SKIP` pruning
  is reported in a `pruned` list instead of a status note, so a normal home or Node/Python checkout
  with `.cache`/`node_modules` can produce exit 0 while unreadable or unvisited roots still exit 6.
- **Vendor trees are excluded from repository inventories.** Both `git ls-files` inventories and
  `git grep` get glob pathspec exclusions for vendor/cache directories, keeping root-level ignored
  files such as `.env` searchable.
- **Non-UTF-8 paths are printed safely.** Output strings are sanitized before text and JSON output,
  so a lone surrogate from a non-UTF-8 filename no longer raises UnicodeEncodeError.
- **Nested symlinks are reported once.** `_scan_tree` passes `check_links=False` after judging the
  link itself, and `scan_git_refs` no longer walks the same refs tree twice when common == gitdir.
