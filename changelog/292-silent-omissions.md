### Fixed

Six ways the decommission gate could report "safe to remove" without having looked, all the same
failure mode: an omission or an over-broad exemption that leaves no trace in the output.

- **Admin-installed user units were not scanned.** `/etc/systemd/user` and `/run/systemd/user` were
  outside `DEFAULT_UNIT_DIRS` and outside the home scan, so an inactive service there could start
  later and pull the old tree back after a clean exit 0.
- **The parent process was excluded before its cwd was inspected.** A supervisor that launches the
  audit from inside the tree being deleted survives the audit, so its dependency is real.
- **Directory symlinks were neither descended nor counted.** `os.walk` does not follow them, and they
  never appear in `filenames`, so `~/.config/app -> /srv/old` produced silence in both directions.
- **A symlinked file's *target* was never matched.** The needle can sit in the link target while the
  file's own content says nothing: a unit symlinked into the tree read as clean.
- **A command line mentioning the script name exempted any process.** `tail -f …/audit_legacy_references.py.log /srv/old/data` is a real dependency and was skipped; exemption is by PID (the
  process's own invocation chain) instead.
- **A relative `--repos-root` made the exclusion uncomparable**, so the old checkout was discovered
  as its own external dependency, and **`/backup/srv/old` matched the needle `/srv/old`** because only
  the trailing boundary was checked.
- **A misspelled explicit root read as "none".** `--home /home/flpi` printed an empty category and
  still exited 0; a root the caller named explicitly must exist or the audit is incomplete.
