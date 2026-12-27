### Fixed

- **Include parsing.** `path = /outside/shared.conf # shared settings` is valid Git and Git honours it,
  but the audit split the raw line and treated the comment as part of the filename, so the include
  file was never opened and a `core.hooksPath` inside it was missed. Trailing comments are stripped
  quote-aware, and the effective configuration is now also read from Git's own parser
  (`git config --list --show-origin`), which resolves every include rule — comments, quoting,
  `includeIf` conditions and nesting — that a line splitter cannot.
- **Truncated configuration.** More than the traversal bound could be visited at one nesting level and
  the rest were dropped without a word. Running out of the bound is now reported as incomplete
  coverage, as the alternates walk already does.
