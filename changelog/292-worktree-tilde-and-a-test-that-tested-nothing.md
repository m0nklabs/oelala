### Fixed

- **Relative `core.worktree`.** The value is relative to the git directory, not to the checkout:
  `workspace/survivor/.git/config` with `core.worktree = ../../old` names `workspace/old`, which git
  confirms with `rev-parse --show-toplevel`, while the audit resolved it to the directory above
  `workspace`.
- **`~` spelling.** A `core.hooksPath = ~/old/hooks` value was discarded before resolution, so the
  home-directory spelling of the same path went completely uninspected. The tilde is expanded first.

### Changed

- **A regression that verified nothing.** The signalled-`git grep` test failed *every* subprocess and
  supplied a non-empty stderr, so the incomplete-audit note it asserted on was produced by the
  configuration inspection and by the stderr, not by the signal handling it names. Removing that
  handling left it green. It now fails only `git grep`, with empty stderr.
