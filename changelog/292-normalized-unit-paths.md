### Fixed

- A systemd directive that reaches the audited tree through `..`
  (`WorkingDirectory=/srv/x/../old`) is reported even when no symlink is involved: the normalised
  absolute spelling is checked as well as the decoded value, while the original value stays intact
  for link-chain inspection.
