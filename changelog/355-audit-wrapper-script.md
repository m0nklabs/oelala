### Fixed
- `scripts/audit_legacy_references.py`: an ancestor wrapper that only passes the audited path
  to the audit (`sh /opt/gate.sh --path /srv/old`, also under `env`/`timeout`) is no longer
  reported as a live reference. The ancestor command-line exemption no longer requires the
  audit script name in the wrapper's command line; it still reports an ancestor that executes
  code inside the audited tree (`python /srv/old/supervisor.py`, `/srv/old/bin/app`, inline
  `sh -c` code), and the separate ancestor cwd check is unchanged (#355).

### Added
- Regression tests in `tests/test_audit_legacy_references_wrapper.py` covering wrapper
  arguments (plain, `--path=`, `timeout`, `env`, inline `sh -c`), real script, executable and
  inline-code execution in the tree, relative script paths, a wrapper whose cwd is inside the
  tree, an unrelated wrapper-like process and a same-prefix sibling path (#355).
