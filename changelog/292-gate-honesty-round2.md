### Fixed

Six more ways the decommission gate could be wrong in either direction, from the review on `c256873`:

- **A regular file was accepted as a directory root.** `--home /path/to/a/file` exists, so the
  validation passed while the scanner returned an empty list for it; `--proc-root` was not validated
  at all. Roots are now checked for the type their scanner needs.
- **Relative symlink targets were not matched.** `../../../srv/old/deploy/foo.service` starts with
  dots, so the leading boundary rejected it and a unit depending on the tree read as clean. Targets
  are resolved against the link's parent and normalised — `units/../srv/old` does not contain the
  needle literally until `..` is collapsed.
- **Git colouring could hide a reference.** With `color.grep=always`, Git wraps matches in ANSI
  escapes and the escape before the needle ends in `m`, which the boundary check reads as a path
  character: `git` found the reference and this scanner reported none. `git grep --color=never`.
- **The ancestor exemption was too broad.** An ancestor's command line was skipped entirely, so a
  supervisor that happens to sit in the ancestry and runs `/srv/old/supervisor.py` from another
  directory had its independent dependency discarded. Only an ancestor whose command line actually
  invokes this audit is exempt.
- **Symlinked checkouts under `--repos-root` were neither searched nor reported.** Same blind spot
  `scan_tree` had; they are now recorded as incomplete coverage.
- **Exclusion ran too late.** Pruning and symlink inspection happened before the exclusion check, so
  the excluded checkout's own `models/` directory produced an "incomplete audit" note about itself
  and a directory symlink inside it a self-reference — exit 6 or 1 caused by the tree we skip.

Also, the crontab test only covered the empty case: a successful read containing a real reference now
has its own test asserting exit 1, which is what closes the integration path.
