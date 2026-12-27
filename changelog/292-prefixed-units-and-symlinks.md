### Fixed

Three more ways the decommission gate could report "safe to remove" without having looked:

- **systemd's ignored-failure prefix.** `ExecStart=-/srv/old/bin/app` and
  `EnvironmentFile=-/srv/old/.env` were rejected because the leading dash reads as a
  path-continuation character, so a unit that really depends on the tree counted as clean. A dash
  that itself starts a token is now allowed; `a-/srv/old` still does not match, because there the
  dash continues a path segment.
- **Tracked file symlinks inside a repository.** `git grep` skips symbolic-link entries and discovery
  recorded only *directory* symlinks, so a repo file symlink pointing into the tree was neither
  matched nor reported. `scan_repos` now inspects every tracked symlink's target.
- **Relative roots with relative link targets.** A unit symlink with a relative target, scanned
  through a relative `--units-dir`, produced a relative path that can never equal the absolute
  needle. The normalised target is now absolute.
