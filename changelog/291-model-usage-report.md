### Added

- `scripts/report_model_usage.py`: measures which model weights any workflow, adapter or registry
  still references, so pruning proposals are based on evidence instead of guesses. Reference
  counting covers three roots (workflow JSON, backend source, `docs/` registries) and reports three
  buckets — referenced by a workflow, referenced only by code, referenced nowhere — with sizes.
- Symlinked weights are listed with their target and counted as **zero bytes**: several entries in
  this repo point at another mount, so following them would claim tens of gigabytes that deleting
  the link would never free.
