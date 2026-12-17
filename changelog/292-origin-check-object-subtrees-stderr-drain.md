### Fixed

- **The configuration origin is judged even when its hooks are clean.** A `GIT_CONFIG_GLOBAL` file
  inside the audited tree whose `core.hooksPath` pointed at a clean external directory set
  `inspected` and skipped the origin check, so the CLI exited 0 although deletion removed the
  surviving repository's global configuration. The origin is checked before any branch can skip it.
- **Object-store subtrees.** Loose-object directories (`objects/ab`) and pack files linked into the
  audited tree were never inspected — only the store root, the pack directory and
  `info/alternates` were. A bounded, link-only inventory now walks the store; a linked directory's
  entries are inventoried for links, and any subtree a bound or unreadable listing prevents is
  reported as incomplete.
- **stderr draining during `git grep`.** The stderr reader kept only `MAX_GREP_STDERR` bytes and
  stopped, so a child writing more diagnostics than that plus the pipe capacity blocked until the
  120-second timeout. The reader now keeps the bounded prefix but drains stderr to EOF.
