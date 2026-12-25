### Fixed

- Execution files and absolute `Exec*` script arguments are content-scanned, without parsing them
  as units: an external `ExecStart=/opt/start.sh` that invokes `/srv/old/run.sh` is now reported
  instead of passing as clean when the script and the checkout are outside the scanned roots.
  Symlink hits stay attached to the unit directive; scan results are deduplicated per resolved
  execution path.
- Home-directory shorthands in unit path directives (`WorkingDirectory=~` with `User=flip`) are
  reported as unaudited/incomplete coverage, like unresolved `%` specifiers, instead of being
  silently discarded as neither absolute nor a specifier.
