### Added

- **Krea 2 Turbo I2I (reference edit, local)**: new `krea2-local-i2i` adapter (`src/backend/generation/adapters/local/i2i_krea2.py`) turning Krea 2 into an image-to-image edit model via the official ComfyUI template structure — `TextEncodeQwenImageEditPlus` (up to 3 reference images through Qwen3-VL + VAE reference latents) + `FluxKontextMultiReferenceLatentMethod(index_timestep_zero)`, CFGGuider 1.0, euler/simple, 8 steps, full denoise. Verified live on ai-kvm2: 1024×1024 in ~87s cold / ~12s warm.
- The official `krea2_style_reference.safetensors` LoRA (ostris, Comfy-Org mirror) is auto-attached at strength 1.0 by the adapter: without it the reference path produces blocky mosaic artifacts, with it output is clean and prompt-adherent (both verified). Explicit user LoRA selections replace it; an explicit "None" skips all LoRAs.
- **ImageToImage tool**: new "Krea 2 Turbo" engine option (adapter hint `krea2-local-i2i`); SDXL-specific controls (denoise, checkpoint, presets, face processing) hide for it and sampling is fixed at 8 steps / CFG 1.0.
- Live GPU test `tests/gpu/test_krea2_i2i_live.py` covering the full adapter → ComfyUI path.

### Fixed

- `scripts/build_model_catalog.py` crashed on private-mirror LoRA files sitting in the repo root (`ValueError: not enough values to unpack`); root files are now skipped as unclassifiable.
