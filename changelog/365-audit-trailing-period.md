### Fixed
- `scripts/audit_legacy_references.py` now matches a reference followed by a sentence-ending period (`/srv/old.`) while still rejecting filename/path continuations such as `/srv/old.bak` and `/srv/old./bin`; the dash-prefixed systemd form is covered too.
