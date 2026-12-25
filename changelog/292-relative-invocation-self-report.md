### Fixed

- The audit reported its **own invoking shell** as a live reference when it was started with a
  relative script path — `python3 scripts/audit_legacy_references.py --path …`, the documented
  invocation. The ancestor exemption matched only the absolute resolved path, so a wrapper whose
  command line names the script relatively was never exempted. For an ancestor the bare filename is
  sufficient, because its PID being in the audit's own chain already proves it is the invoker; the
  exemption is *not* extended to arbitrary processes, where
  `tail -f …/audit_legacy_references.py.log` remains a real dependency.
