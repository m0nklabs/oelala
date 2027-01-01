### Fixed
- `scripts/audit_legacy_references.py`: an ancestor wrapper that unambiguously forwards the
  audit CLI (`sh /opt/gate.sh --path /srv/old`, including `--path=…` and other audit path
  options such as `--cron-dir`) is no longer reported as a live reference. The wrapper
  forwarding exemption does not require the audit script name; it requires every occurrence
  of the audited path to be the value of the audit's own path options (`--path`,
  `--units-dir`, `--cron-dir`, `--proc-root`, `--repos-root`, `--home`) and every other token
  to be a plain program/script token or recognized audit option/flag. Any wrapper option
  (`sudo -D`, `sudo --user`,
  `bash -c`, `php -f … -c …`, `node -e`), shell cluster/plus option, inline code, config,
  unrecognized launcher or positional path is reported fail-safe, as is an ancestor executing
  code inside the tree; the separate ancestor cwd check is unchanged (#355).

### Added
- Regression tests in `tests/test_audit_legacy_references_wrapper.py` covering plain,
  `--path=`, multiple-audit-option, `timeout` and `env` wrappers, wrapper options, shell
  clusters and plus-options, inline interpreter code, PHP phases/config, relative script
  paths, wrapper executables and cwd inside the tree, unrelated processes and same-prefix
  siblings (#355).
