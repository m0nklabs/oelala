# GPU Integration Tests

Tests in this directory run on the self-hosted GPU runner and have access to:
- Local ComfyUI (localhost:8188)
- Local Backend API (localhost:7998)
- GPU with VRAM
- All installed models

## Running locally

Run from the repository root, with `CHECKOUT` set to its path once in your shell:

```bash
# CHECKOUT is the path to this checkout; set it once in your shell:
#   CHECKOUT=/path/to/checkout
cd "$CHECKOUT"
pytest tests/gpu/ -v
```

Use a Python environment with the GPU dependencies (`torch`, `pytest`, `requests`, `pyyaml`).
Activate that environment first, or point `OELALA_GPU_VENV` at its root and run
`"$OELALA_GPU_VENV/bin/python" -m pytest tests/gpu/ -v`.

## Running via GitHub Actions

Trigger manually or push changes to `src/backend/comfyui_client.py` or `workflows/`.
The workflow resolves the checkout from `$GITHUB_WORKSPACE` and the Python environment from the
repository/org variable `OELALA_GPU_VENV` (a venv root with `torch` and `pytest`), falling back
to `python3` on `PATH`. Service endpoints can be overridden with `OELALA_COMFYUI_URL` and
`OELALA_BACKEND_URL`; the defaults are local. When the GPU, ComfyUI or backend prerequisite is
missing, the job skips with a notice listing exactly what is missing.

## Test markers

- `@pytest.mark.slow` - Tests that do actual GPU generation (skipped by default)

Run slow tests:
```bash
pytest tests/gpu/ -v -m slow
```
