### Fixed

- `.github/copilot-instructions.md` listed ten absolute host paths into this checkout as if they
  were stable facts — paths a fresh clone inherits and every agent then reads as the real layout.
  They are checkout-relative now (`src/backend/`, `ComfyUI/models/`, …). Two cells that the first
  mechanical rewrite garbled (`the checkout rootdocs/`, `the checkout-main-data`) are corrected:
  the storage services' data directories are siblings of the checkout, not part of it, and they
  keep a placeholder rather than being rewritten into nonsense.
- Sixteen further documents (`docs/*.md`, `tests/gpu/README.md`, changelog fragments) still named
  the checkout absolutely; they use `<CHECKOUT>/…` now (`$CHECKOUT` in runnable shell
  fences, where an angle-bracket placeholder is an input redirection to the shell); the MinIO
  migration mirror commands use `${HOST_DATA_DIR:?…}` likewise. The loop
  procedure and its changelog that landed on `main` meanwhile refer to the deployment checkout
  through `$PRD` / the deployment checkout themselves now.

### Added

- `tests/test_no_absolute_repo_paths_in_docs.py`: no committed document may name an absolute path
  whose final component is this repository's name. The pattern matches the *shape*
  (`/home/x/<repo>`, `/srv/<repo>`, `/Users/x/<repo>`), takes the repository name from the git
  remote rather than the directory it sits in, strips URLs first, and allows the generic
  illustrations (`/path/to/…`, `/home/<user>/…`, `/home/runner/work/…`). It scans the root, the
  whole `.github/`, `docs/`, `changelog/`, `scripts/`, `tests/` and `src/` — and its self-check
  drives the real scan against a temporary tree instead of re-testing a copy of the pattern.
