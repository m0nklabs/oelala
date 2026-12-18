### Fixed

- `GPU Integration Tests` resolves the checkout via `$GITHUB_WORKSPACE` and the Python
  environment via the repository/org variable `OELALA_GPU_VENV` or `python3` on `PATH`, with no
  hardcoded home-directory paths and no venv activation. It verifies `nvidia-smi`, `torch`,
  `pytest`, ComfyUI and the backend `/health` status and skips with a notice naming every missing
  prerequisite instead of failing in Setup Python on a machine without the live services.
- The GPU test workflow's service endpoints are configurable via `OELALA_COMFYUI_URL` and
  `OELALA_BACKEND_URL`; tests/gpu/README.md documents the runner variable and local setup.
- The preflight also checks `requests` and PyYAML for the selected interpreter (both are
  imported by `tests/gpu/test_integration.py` at module scope), so a partial GPU venv skips with
  a clear notice instead of failing during pytest collection.
- `tests/gpu/test_integration.py` reads the exported `BACKEND_URL`/`COMFYUI_URL` overrides with
  local defaults, so the configured endpoints are the ones actually tested.
