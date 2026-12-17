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
source /home/flip/venvs/gpu/bin/activate
cd "$CHECKOUT"
pytest tests/gpu/ -v
```

## Running via GitHub Actions

Trigger manually or push changes to `src/backend/comfyui_client.py` or `workflows/`.

## Test markers

- `@pytest.mark.slow` - Tests that do actual GPU generation (skipped by default)

Run slow tests:
```bash
pytest tests/gpu/ -v -m slow
```
