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
- **Directory EnvironmentFiles are inspected.** `EnvironmentFile=` naming a directory (or a glob
  matching one) now scans every contained file through the bounded regular-file rules, reporting
  unlistable directories, the depth bound and the entry budget instead of silently missing them.
- **Oversized binaries are not unaudited repository files.** The `git ls-files` inventory probes
  the first bytes for NUL like `scan_file`, so a tracked 3 MB PNG or ignored binary artifact no
  longer forces exit 6 while oversized text files stay reported.
- **Symlinked path prefixes still exclude the audited tree.** `scan_tree` and `find_repos` compare
  both the lexical and resolved exclude path, so `/home -> /var/home` or a symlinked `--path` cannot
  scan the tree being deleted as an external consumer.
- **Process cmdlines are regular-file reads.** `scan_processes` refuses FIFOs/devices and reads
  cmdline through the bounded metadata reader instead of `read_bytes()`, so an injected proc root
  cannot hang or slurp unbounded input.
- **Relative configuration origins resolve against the repository.** `file:.git/config` emitted by
  `git config --show-origin` is joined to the repository before `_matches` and `_link_hits`, instead
  of resolving against the audit process's cwd.
- **Vendor pathspec names are also reported.** `REPO_SEARCH_SKIP` now contains every vendor/cache
  name and `REPO_VENDOR_DIR_NAMES` is derived from it, so pathspec-excluded trees are reported as
  policy-pruned while source directories (`models`, `build`, `dist`, `checkpoints`, `.local`) stay
  searchable.
- **Symlinked needles search both spellings.** A `--path` through a symlink (including a symlinked
  root) now searches both the supplied and resolved path in literal/`_matches` comparisons, link and
  normalised directive checks, and `git grep` (with both `-e` patterns), while keeping path-boundary
  semantics so `/backup/var/home` is not reported for `/var/home`.
- **Double-slash needles are collapsed.** `normalize_needle()` collapses repeated leading slashes
  that POSIX `normpath` preserves (`//home/...`), so Linux paths written with `//` still match.
- **Quoted shell arguments with escaped paths are reported.** `_unit_path_hits()` checks the decoded
  line for embedded paths in quoted shell arguments, without duplicating existing `decodes to` or
  `normalizes to` findings.
- **Surrogate escapes stay raw.** `_decode_systemd_escapes()` rejects `\uD800`–`\uDFFF` and
  `\U0000D800`–`\U0000DFFF`, keeping the original escape text instead of emitting a lone surrogate
  that crashes later filesystem calls.
- **Linked hooks directories are not traversed.** `_scan_directory()` and `_scan_tree()` report a
  symlinked directory as `linked directory not traversed; NOT audited` instead of walking the
  linked tree in full.
- **Unreadable paths are not certified clean.** `_link_hits()` now `lstat()`s the path up front
  and the link chain reports permission/inspectability errors as `NOT audited` status entries
  instead of treating a non-strict `resolve()` fallback as an ordinary path.
- **Embedded specifiers are reported.** Quoted shell arguments whose specifier-bearing token
  contains a path separator, and specifier-bearing `Environment=` values with a path separator, are
  reported as unaudited instead of being dropped; multiple specifiers on one line produce one note.
- **PID 1 is part of the ancestor walk.** `_ancestor_pids()` now includes PID 1 (stopping at its
  ppid 0), so a container-init shell that invoked the audit is not reported as a live reference.
- **A shared configured hooks tree is scanned once.** `scan_repos()` passes a seen-hooks set to
  `scan_git_config_semantics()`, so an effective `core.hooksPath` shared by several repositories is
  inspected once while the first scan's hits remain counted.
- **Reverse symlink aliases are documented.** The module docstring, `--path` help and
  `normalize_needle()` docstring state that literal text must use the supplied spelling (or its
  resolved form), while structured directives and link checks resolve both; no incomplete reverse
  alias heuristic is attempted.
- **Tilde references are searched.** Needles under a home directory (`--home` or `Path.home()`)
  now also search their `~/<rest>` spelling in `_matches`, `git grep -e`, dotfiles, unit literal
  checks, cron and git configuration values, including supplied and resolved spellings;
  `_cron_command_paths()` accepts `~` paths.
  - **Unreadable object-store entries are not dropped.** `_scan_object_subtrees()` classifies
    entries with `lstat()` and emits a `NOT audited` status entry for any error other than
    `FileNotFoundError`, so an unsearchable loose-object directory can no longer hide a linked
    object file or directory.
  - **Environment assignments are inspected.** `Environment=KEY=/path` values are link-checked,
    and `KEY=/path` lines in `EnvironmentFile=` files are parsed with the same assignment rules;
    specifier-bearing values and `~` shorthands are reported unaudited instead of dropped.
  - **Tilde user spellings are searched.** Home roots under `/home/<user>` or `/Users/<user>`
    also search the `~<user>/<rest>` spelling in `_matches`, `git grep -e`, cron and config checks.
- **Colon-separated environment paths are inspected.** `Environment=` values split on unescaped
  colons (`PATH=/opt/active:/usr/bin` and reversed order), `EnvironmentFile=` assignment lines use
  the same rule, and cron assignment tokens (`PATH=...`) have each path component inspected.
- **Cron expanded and normalised paths are matched.** `_cron_line_hits()` compares
  `Path(value).expanduser()` and its `os.path.abspath()` normalisation against the needle (including
  unresolvable `~<user>` fallback under `/home` and `/Users`), emitting a reference hit without
  duplicating a line that already matched literally.
- **Additional path-valued directives are covered.** `MountImages=`, `ExtensionImages=`,
  `ExtensionDirectories=` and `LoadCredential=` inspect their path components;
  `LoadCredential=ID:PATH` splits the ID prefix and the ID-only form stays quiet.
- **Permission errors from path probes are status notes.** Probes use guarded `lstat()`/`stat()`
  helpers across root validation, Git metadata/hooks/refs/config, unit/cron/process/repo/tree
  scanning, environment directories and unit glob expansion, so an unsearchable parent reports
  `NOT audited` (exit 6) instead of aborting with a traceback.
- **Plain object-store directories at the depth bound are reported.** `_scan_object_subtrees()`
  emits a `NOT audited` status note for an untraversed plain directory at `MAX_OBJECT_DEPTH`, not
  only for a linked one.
- **Standalone crontab environment lines are inspected.** `_cron_command_text()` now recognizes
  assignment-only crontab lines such as `PATH=/opt/active/bin:/usr/bin` (no schedule fields), so
  `_cron_line_hits()` splits and inspects their colon-separated paths in both cron files and
  `crontab -l` output; comments and non-assignment short lines remain quiet.
- **Shell-embedded Exec paths are inspected.** Quoted command arguments following `-c`/`-lc`-style
  shell options are parsed for absolute, home-relative and specifier-bearing path words, which are
  link-checked, normalised and reported like other Exec path arguments.
- **Editable-install pointer files are inspected inside pruned venv/local directories.**
  `site-packages/*.pth`, `*/direct_url.json` and `pyvenv.cfg` inside skipped `.venv`, `venv`,
  `venvs`, `site-packages` and `.local` trees are read for references and link/normalised paths;
  repo pointer directories and tracked/untracked pointer files use the same bounded inspection,
  with unreadable pointer coverage reported as `NOT audited`.
- **Other users' cron spools are on the default cron roots.** `/var/spool/cron/crontabs` and
  `/var/spool/cron` are scanned by default, and an unreadable spool root produces the documented
  incomplete audit (exit 6) instead of silence.
- **Typo'd tilde roots do not crash the CLI.** All `Path.expanduser()` calls are guarded through a
  safe helper: an unresolvable `--path` tilde is a usage error (exit 2), unresolvable `--home`/
  other root tildes produce status/missing-root notes (exit 6), and `normalize_needle()`,
  `scan_units()` and `scan_cron()` report guarded failures instead of `RuntimeError` tracebacks.
- **Shell `$HOME` and `${HOME}` spellings are searched and inspected.** Needle expansion derives
  `$HOME/<rest>`, `${HOME}/<rest>` and bare `$HOME`/`${HOME}` forms for literal scans and
  `git grep -e`; cron and quoted-Exec path extraction keeps those tokens and resolves them
  against the audited home for link/normalisation checks, reporting a home-shorthand status note
  when no home is known.
- **NUL escapes no longer abort unit inspection.** `_decode_systemd_escapes()` preserves a
  decoded NUL as its escape text (`\x00`, `\0`, `\^@`, `\u0000`) and the unit scanner reports a
  NUL escape as unaudited; link and path probes catch `ValueError` alongside `OSError`, so a
  literal NUL becomes a status note instead of a traceback.
- **Pointer budgets count pointer entries only.** `_scan_pointer_tree()` and
  `_scan_repo_pointers()` consume `MAX_POINTER_ENTRIES` for pointer files, symlinks and named
  pointer directories rather than every plain file walked, so ordinary large venv/local trees
  complete clean while a genuine pointer overflow still reports `NOT fully audited`.
- **Tilde paths resolve against every audited home root.** Cron `~/...`, `.pth`/pointer values,
  Git `core.hooksPath`/`core.worktree`/`core.excludesFile`, `include.path` and unit `~/...`
  values expand against each known home root (including explicit `--home`) instead of only the
  audit process's `$HOME`; bare unit `~`/`~user` stay unaudited while a link reference is still
  reported when the literal scan finds it.
- **Symlinked pruned directories are policy, not unscanned.** `scan_tree()` and `find_repos()`
  no longer count directory symlinks whose names are in `SKIP_DIR_NAMES`/`REPO_SEARCH_SKIP` as
  unsearched coverage; their link targets are still link-checked, and non-skipped symlinked
  directories remain reported.
- **JSON-escaped slash spellings are searched.** Needle expansion derives the `\/`-escaped form
  of each absolute spelling so JSON/YAML references such as `\/srv\/old-checkout\/data` match
  literal scans and `git grep -e`.
- **Repository pointer scanning uses a bounded Git inventory.** `_scan_repo_pointers()` no
  longer walks every checkout directory; it consumes a pointer-filtered `git ls-files` listing
  (pointer filenames, `*.pth`, and pointer directory entries) while preserving pointer budgets,
  link hits and `NOT audited` statuses for failed or unreadable inventories.
- **Default unit directories expand against every audited home.** `default_unit_dirs()` and
  `scan_units()` resolve `~/...` unit roots against all known home roots (including explicit
  `--home`) rather than only process `$HOME`; user units under `.local/share/systemd/user` are
  scanned correctly when the audit runs with `HOME=/root` and a separate `--home`.
- **Shell `-c`/`-lc` cron commands are inspected.** `_cron_command_paths()` runs the shell-embedded
  path extractor over the quoted command token after `-c`/`-lc`, so symlink, `~/active` and
  `$HOME/active` references inside `sh -c '...'` cron jobs are link-checked on commands from both
  cron files and `crontab -l` lines.
- **Hook and refs tree walks are bounded and prune vendor trees.** `_scan_tree()` and
  `_scan_directory()` share a `MAX_TREE_ENTRIES` entry/file budget that reports an incomplete-audit
  status when exceeded, skip `SKIP_DIR_NAMES` vendor/cache directories (with a policy summary)
  while still link-checking their symlinks, and keep finding real hook references.
- **Symlinked pointer directories are followed and scanned.** `scan_tree()`, `_scan_pointer_tree()`
  and `_scan_repo_pointers()` resolve symlinked `.venv`/`venvs`/pointer child directories and scan
  their `.pth`/pointer metadata under the shared pointer budget, with resolved-directory loop
  protection; missing, non-directory or unreadable targets produce an explicit NOT-audited status.
- **Loose object files do not exhaust the object-store budget.** `_scan_object_subtrees()` counts
  only directories, symlinks and inspectable linked entries against `MAX_OBJECT_ENTRIES`;
  plain `.git/objects` regular files are streamed past without consuming the budget, while a real
  directory/link overflow still reports `NOT fully audited`.
- **Quoted stream directives keep their path.** `StandardInput=`/`StandardOutput=`/`StandardError=`
  values are split/unquoted before the scheme is checked, so
  `StandardOutput="file:/opt/active dir"` is link-checked instead of dropped.
- **`--path ~/...` follows the audited home.** `normalize_needle()` and `collect()` expand leading
  `~/` against the explicit `--home` (with guarded `~user` handling), so
  `HOME=/root --path '~/checkout' --home /home/example` audits `/home/example/checkout`.
- **Additional unit path directives are inspected.** `ProtectSystem=`, `ProtectHome=` and
  `LoadCredentialEncrypted=ID[:PATH]` path values are extracted and link-checked with the other
  unit path directives.
- **Directory scans stream under their budgets.** `_scan_tree()`, `_scan_directory()`,
  `_scan_pointer_tree()`, `_environment_directory_hits()` and `scan_units()` stream entries with
  `os.scandir` instead of materialising sorted listings before the entry budgets apply.
- **The audited path's own symlink alias is not a reference.** `_exclude_path_variants()` carries
  lexical, resolved and resolved-root spellings of `--path`; `scan_tree()` (directories and
  filenames), `find_repos()` and `scan_repos()`'s symlink inventory skip that excluded entry before
  link inspection while still reporting real references.
- **Socket unit addresses are inspected.** `ListenStream=`, `ListenDatagram=`,
  `ListenSequentialPacket=` and `ListenFIFO=` are unit path directives; filesystem paths are
  link-checked while IP/abstract addresses stay filtered.
- **Anacrontab jobs are parsed and scanned.** `/etc/anacrontab` joins `DEFAULT_CRON_ROOTS`, and the
  cron semantic pass recognises `period delay job-id command` and `@period delay job-id command`
  anacron lines (assignments/comments skipped) for literal and command-path checks.
- **Pointer tree walks have a directory bound.** `MAX_POINTER_DIRECTORIES` (capped by
  `MAX_POINTER_ENTRIES`) bounds queued pointer subdirectories with a `NOT fully audited` status,
  prioritises pointer-named directories, and preserves pointer discovery in ordinary venvs.
- **Glob matches are checked against the audited path itself.** `_unit_glob_hits()` compares every
  expanded match and intermediate path with `_matches()` before link inspection, so
  `PathExistsGlob=`, `ConditionPathExistsGlob=` and `EnvironmentFile=` globs that expand directly
  to the audited path report a reference instead of exiting clean.
- **Subprocess capture has a stdout deadline.** `_run_capture_bounded()` reads stdout with
  `select` and a deadline, kills the child process group when a descendant keeps the pipe open,
  and surfaces a timeout/incomplete-audit status through the existing truncation path while normal
  git captures keep working.
- **Quoted `~/` roots resolve against audited homes.** `_expand_audited_roots()` is shared by
  `scan_cron()` and `collect()` for `--cron-dir`, `--repos-root` and `--proc-root`, expanding
  `~/...` against every audited home (including `--home`) and iterating all resolved roots.
- **Tilde root validation uses the audited home.** `_bad_root()` and the inside-the-tree guard in
  `main()` resolve explicit `~/...` roots against every audited home (including `--home`), the same
  way `collect()`, `scan_cron()`, `scan_units()` and `default_unit_dirs()` do, so
  `HOME=/root --home /home/flip --cron-dir '~/cron'` is no longer reported as a missing root and a
  `~/...` root that lies inside the audited tree is still caught by the guard.
- **Glob expansion treats a matched regular file as no match.** `_expand_unit_glob()` ignores
  `NotADirectoryError` from `os.scandir()` and `lstat()` when an earlier wildcard matched a regular
  file, so a unit directive such as `EnvironmentFile=/etc/app/*/app.env` with a sibling
  `/etc/app/README` is expanded cleanly instead of marking coverage incomplete (exit 6).
