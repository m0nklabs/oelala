### Added

- **Four new MiniMax-H3 LoRAs** downloaded to the SSD store (`minimax-h3/`), registered in `docs/lora_registry.yaml` and synced to the public delivery mirror (`bomehika/oelala-loras`):
  - `Minimax_H3_Unlocked_V2.1.safetensors` — The_Midnight_Lab guardrail-unlock LoRA (dual-mode T2V+I2V, explicit details from text in V2.1).
  - `h3_ref2va_furrycumshot_v1-5_5900.safetensors` — Opossum_ cum physics/textures LoRA for the ref2va variant (strength 0.5-0.85, no trigger word).
  - `H3_DR34ML4Y_P1.safetensors` — DR34MSC4PE All-In-One H3 preview 1 (trigger words `m15510n4ry`/`bl0wj0b`/`d0ubl3_bj`/`d0gg1e`/`c0wg1rl`, early preview).
  - `epic_cumshots-MiniMaxH3-ALPHA-CUMSH0T.safetensors` — EpicStuffs experimental cumshot LoRA (trigger word `CUMSH0T`, I2V/R2V, strength 1.0).
- Also landed on the mirror: `HMNSFW-AIO-V2.5.safetensors` (added 2026-10-04, had never been synced).

### Fixed

- `docs/model_catalog.yaml` + `docs/MODEL_CATALOG.md` regenerated (230 entries) so the new LoRAs appear in the inventory.
