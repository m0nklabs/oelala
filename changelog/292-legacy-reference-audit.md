### Added

- `scripts/audit_legacy_references.py`: the gate for deleting an old checkout. It scans systemd
  units, cron, running processes (cwd and cmdline), home configs and other git repositories for one
  path and exits non-zero when a reference remains, so a decommission script can refuse to delete.
  Every root is injectable, files over 2 MB are skipped (model weights made a first version take ten
  minutes) and VCS/vendor/model directories are pruned.
- First run against the current production tree found **16 process references** (the four service
  processes holding the old checkout as their working directory) and **276 references in other
  repositories** — including `.github/copilot-instructions.md` in this repo, which hardcodes host
  paths in violation of rule 6.
