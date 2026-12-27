### Fixed

- **Relative `core.hooksPath`.** A surviving checkout with `core.hooksPath = ../old/hooks` was
  certified clean: the textual pass only resolves keys named `path`, and the Git-parser pass compared
  the unexpanded value with an absolute needle, which a relative value can never contain. Path-valued
  entries are now resolved against the hook execution directory — the worktree root, or `$GIT_DIR`
  for a bare repository — because that is what a relative hooks path is relative to.
- **Link traversals counted path components.** `_link_chain` spent its bound on ordinary directory
  names, so a deeply nested unit reached the links only after the budget was gone and its chain was
  certified clean without being walked. The bound counts symlink hops now, and exhausting it is
  reported as incomplete coverage instead of silence.
