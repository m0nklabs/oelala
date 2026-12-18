### Fixed

- `GPU Integration Tests` resolves the checkout via `$GITHUB_WORKSPACE` and the Python
  environment via the repository/org variable `OELALA_GPU_VENV` or `python3` on `PATH`, with no
  hardcoded home-directory paths and no venv activation. It verifies `nvidia-smi`, `torch`,
  `pytest`, ComfyUI and the backend `/health` status and skips with a notice naming every missing
  prerequisite instead of failing in Setup Python on a machine without the live services.
- The GPU test workflow's service endpoints are configurable via `OELALA_COMFYUI_URL` and
  `OELALA_BACKEND_URL`; [tests/gpu/README.md] documents the runner variable and local setup.
