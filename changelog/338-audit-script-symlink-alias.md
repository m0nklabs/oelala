### Fixed
- `scripts/audit_legacy_references.py` now detects a referenced `Exec*`/cron script that names
  the audited tree only through a symlink alias: `_execution_content_hits()` scans script
  content with `script_semantics=True`, extracting absolute and home-relative shell path words
  (`_shell_embedded_paths`) and link-checking each with `_link_hits`, so
  `exec /opt/active/run.sh` with `/opt/active -> <audited tree>` records a hit instead of
  exiting clean (#338).

### Changed
- Chose path-word extraction plus link-chain inspection over blanket "incomplete coverage"
  notes for referenced scripts: concrete `/`, `~/` and `$HOME/...` path words are inspected
  (home shorthands resolved against the audited home roots; unresolvable home shorthand
  spellings are reported NOT audited), while relative words, comments and non-path tokens such
  as `date +%Y` or `printf %s` are ignored so ordinary script text produces no new hits or
  exit-6 noise. Literal matching, unit/cron semantics and unit-directive link hits are
  unchanged.
