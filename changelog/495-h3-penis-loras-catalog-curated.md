### Added
- Registered the MiniMax-H3 LoRAs "Detailed Penis - H3" (Civitai 3054540, `minimax-h3/detailed_penis_H3_v1.safetensors`, no trigger words, strength 0.6-1.0, default 1.0) and "Penis Lora - H3" (Civitai 2895526, `minimax-h3/PLORA_H3_V2-step00006300.safetensors`, required trigger `PENISLORA`, default 1.0) in `docs/lora_registry.yaml` with creators, versions, trigger words/mode/examples, strengths, modes and usage notes.
- Model catalog LoRA entries now carry curated usage facts from `docs/lora_registry.yaml` in a `curated` block (`recommended_strength`, `strength_range`, `trigger_words`, `trigger_mode`, `trigger_examples`, `usage_notes`), and `docs/MODEL_CATALOG.md` gains a "Curated LoRA settings" table with trigger words, trigger mode, recommended strength and strength range.
- Generator tests for the flat private-mirror regression, curated facts/defaults and registry path/basename matching.

### Fixed
- `scripts/build_model_catalog.py` no longer crashes with `ValueError: not enough values to unpack` on root-level `.safetensors` files in the private LoRA mirror: flat files merge by basename into the matching LoRA entry (unmatched files are skipped) and nested mirror files keep their own entry.
- Slash-prefixed registry entries such as `minimax-h3/<file>.safetensors` now match their catalog LoRA entry, so installed MiniMax-H3, LTX and sounding LoRAs carry curated metadata (previously only bare-filename entries matched).

### Changed
- Regenerated `docs/model_catalog.yaml` and `docs/MODEL_CATALOG.md` from the host state: 228 → 230 entries, 132 → 151 LoRA entries, 78 LoRAs with curated settings (including the Stomach Bulge and Sulphur-3 entries merged via #484/#485). Legacy models whose extra model root (`ComfyUI/extra_model_paths.yaml`) is no longer present on this host are dropped from the catalog.
