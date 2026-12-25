### Fixed

- An assignment-style execution argument naming a path
  (`ExecStart=/usr/bin/env --chdir=/opt/active /usr/bin/true`) is inspected; previously the
  `--chdir=` token was discarded because it does not start with `/`.
- Sandbox path prefixes are stripped: `ReadWritePaths=+/opt/active` (systemd's `+` keeps the
  path in the namespace) no longer hides a linked directory.
- Truncated `git ls-files` inventories are reported even when the killed child exits non-zero:
  truncation handling is independent of the return code in both inventory handlers, and the
  partial list is still scanned for oversized files and symlinks/unit files.
