### Fixed

- **The worktree-local `HEAD` is inspected too.** A linked worktree whose own `HEAD` (in its
  `worktrees/<name>` gitdir) is symlinked into the audited tree read as clean: the metadata pass
  checked only the common directory's `HEAD`. Both metadata directories are judged now.
- **Metadata reads are bounded.** A Git configuration file, an `objects/info/alternates` file and
  the captured `git config --list --show-origin` output were read whole, so a multi-gigabyte
  malformed file — or a valid configuration with huge comments — exhausted memory before the
  incomplete-audit report. File reads are capped at `MAX_METADATA_BYTES` and report truncation; the
  config capture runs through the same bounded runner as `git grep` (cap `MAX_GIT_CONFIG_OUTPUT`)
  and is killed past the bound.
