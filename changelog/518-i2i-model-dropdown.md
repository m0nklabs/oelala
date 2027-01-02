### Added
- I2I Transform and AI Edit now share an always-visible **Model** card with a detailed dropdown
  and selected-model panel (active label, family, format, engine, model file and description).
- Transform options are engine-aware: local engine lists CyberRealistic Pony, Pony Diffusion V6 XL
  and ReaPony V9; cloud engine lists the RunPod worker-supported Pony Diffusion V6 XL (default)
  and Juggernaut XL Ragnarok, noting that cloud checkpoints are fetched on demand.
- AI Edit exposes the real Qwen-Image-Edit 2511 variant (`default`,
  `qwen_image_edit_2511_fp8mixed.safetensors`, fp8mixed, RunPod worker, 40 steps / CFG 4 normal,
  4 steps / CFG 1 with Lightning).

### Fixed
- Switching local ↔ cloud engine falls back to the new engine's default checkpoint when the
  current selection is unavailable there (and stale saved selections are normalized on load).
- Removed the duplicate Transformation-card model select, the old I2I Edit Model card and the
  stale JIB Mix tooltip/banner/TODO copy.
- RunPod I2I worker `collect_required_model_filenames` now detects `ckpt_name` from
  `CheckpointLoaderSimple`, so referenced cloud-transform checkpoints download on demand.

### Notes
- **Worker rebuild required:** the cloud-transform checkpoint download fix is in
  `deploy/runpod-i2i/handler.py`; the RunPod I2I worker image must be rebuilt and deployed before
  cloud-transform checkpoints (Pony Diffusion V6 XL, Juggernaut XL Ragnarok) download on demand.
  Until then the deployed worker does not detect `ckpt_name`, and a cloud transform using a
  checkpoint absent from the image fails. Operator follow-up; this PR does not rebuild or deploy
  the worker.
