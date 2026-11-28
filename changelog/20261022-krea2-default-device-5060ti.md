### Fixed

- **Krea 2 speed: model moved to the RTX 5060 Ti.** The krea2 workflow loaded the 13.5GB INT8 UNet onto the 12GB RTX 3060 (96% full), forcing ComfyUI to stream weights from RAM every run: 183–232s per 1024×1024 image. GPU enumeration is now pinned by UUID in `deploy/comfyui.service` (index pins flipped between boots), making cuda:0 = RTX 5060 Ti 16GB the ComfyUI default device; plain workflows (krea2, sdxl, qwen, hand-written MCP/agent graphs) land there automatically. Measured: **12.4s/image warm**, 76s cold.
- **Flux 2 DisTorch2 strings remapped** to the new device order (`cuda:0,8gb;cuda:1,4gb;cpu,*`, compute device `cuda:0`) in `t2i_flux2.py` + docs. `--default-device` must not be used in the unit: `main.py` rewrites `CUDA_VISIBLE_DEVICES` from raw indices and wipes the UUID pin.

### Changed

- Device mapping docs updated (`AGENTS.md`, `docs/ARCHITECTURE.md`, `docs/GPU_DEVICE_MAPPING.md`, `docs/skills/comfyui-generation.md`, `.github/copilot-instructions.md`): cuda:0 = 5060 Ti (primary compute + default device), cuda:1 = 3060 (donor).
