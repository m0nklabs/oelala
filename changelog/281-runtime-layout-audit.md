### Added

- `docs/RUNTIME_LAYOUT.md`: the audit behind #281 — what the app needs at runtime, the
  `project_paths` seam (every helper resolves inside the checkout, none configurable), the seven
  literals that bypass it, and the target `<CENTER>` layout with the rules for moving there.
  Records two concrete findings: the LoRA root lives as four literals in three modules (only one
  reads its env var), and the upload/generated directories are hardcoded to `/tmp` — volatile
  storage that a reboot or tmpfiles sweep clears, invisible to the ratchet because its pattern does
  not include `/tmp`.
