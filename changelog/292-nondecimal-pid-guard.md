### Fixed

- `scan_processes()` accepts only decimal process-directory names before converting a name to
  an integer. A non-decimal Unicode digit such as `²` passed `str.isdigit()`, then `int()`
  raised `ValueError` while reading an injected `--proc-root`, aborting the audit instead of
  returning a verdict.
- Corrected the exit-code wording in `changelog/292-status-entries-unused-helper.md`: policy
  pruning of a `SKIP_DIR_NAMES` directory returns exit 0, not exit 6.
