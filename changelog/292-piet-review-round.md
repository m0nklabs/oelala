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
- **Repository pruning keeps source directories.** The vendor pathspec list is now restricted to
  unambiguous vendor/cache names (`node_modules`, `__pycache__`, `.venv`, `venv`, `venvs`,
  `.mypy_cache`, `.pytest_cache`, `.cache`, `.npm-global*`, `site-packages`, `.next`, `_work`);
  tracked references under `models/`, `build/`, `dist/`, `checkpoints/` and `.local/` are found
  again while ignored `node_modules` stays excluded.
- **Tilde process roots are expanded.** `collect()` now calls `expanduser()` on `--proc-root` before
  scanning, so `--proc-root '~/proc'` does not silently scan nothing.
- **Oversized binaries are skipped.** `scan_file()` probes the first bytes for NUL before emitting
  the oversized-file status note, so a >2 MB binary such as `/usr/bin/python3` no longer forces
  exit 6; oversized text files are still reported as unaudited.
- **Unreadable process roots are incomplete.** `scan_processes()` catches listing errors and emits
  a status note instead of raising `PermissionError` and aborting with a traceback.
- **Non-UTF-8 crontabs do not abort.** `crontab -l` output is decoded with `errors="replace"`, so a
  stray non-UTF-8 byte cannot raise `UnicodeDecodeError` and kill the gate.
- **Out-of-range `\U` escapes stay raw.** `_decode_systemd_escapes()` bounds 8-hex `\U` escapes to
  `0x10FFFF` and keeps the original escape text for larger values instead of calling `chr()`.
