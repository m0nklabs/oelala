### Fixed
- The Upscale tool and `GET /upscale/models` no longer advertise the non-functional video `quality` (SeedVR2 3B) preset. The adapter's unused SeedVR2 model/credit mappings and fail-fast guard are removed; `fast` and `balanced` are unchanged, and a stale `upscale_preset=quality` request falls back like any other unknown preset.

### Changed
- Video upscale docs now record that the SeedVR2 models remain on disk under `models/SEEDVR2/` but are not wired to a preset: ComfyUI 0.47 core loaders (`UNETLoader` reads `models/diffusion_models`/`models/unet`, `VAELoader` reads `models/vae`) do not scan `models/SEEDVR2/`, and the old `ComfyUI-SeedVR2_VideoUpscaler` loader pack is not installed. The legacy Dutch working notes in the touched inventory file were translated to English.
