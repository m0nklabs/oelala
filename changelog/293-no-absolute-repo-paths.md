### Fixed

- `.github/copilot-instructions.md` listed ten absolute host paths into this checkout as if they
  were stable facts — paths that a fresh clone inherits and every agent then reads as the real
  layout. They are now checkout-relative (`src/backend/`, `ComfyUI/models/`, …).
- New ratchet `tests/test_no_absolute_repo_paths_in_docs.py`: no committed document may name an
  absolute path whose last component is this repository's own name. It matches the shape rather
  than a machine, so it holds on any host, and it fails with `file:line`.
