### Fixed

- `scripts/audit_legacy_references.py`: shared git-config origins (system/global config) that produced findings are reported once across repositories instead of once per checkout, while each repository's local config and repo-relative values are still inspected (#333).
