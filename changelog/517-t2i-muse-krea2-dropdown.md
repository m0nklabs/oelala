### Added

- Muse by Stable Yogi Krea 2 V4.5 (INT8-ConvRot) is now selectable in the Text-to-Image tool and
  routed through the `krea2-local-t2i` adapter with its published defaults: 10 steps, CFG 1.0,
  euler/beta.
- Detailed T2I model dropdown with model families as option groups, per-model specs in the
  option text, and a selected-model detail panel (family, quantization/format, recommended
  steps and CFG or guidance, sampler/scheduler, description).
- Frontend tests for the model dropdown, Muse defaults and generated payloads
  (`TextToImageTool.models.test.jsx`), plus backend tests for Muse/Turbo selection, explicit
  steps/cfg overrides, unknown-checkpoint fallback and model-only LoRA wiring.

### Changed

- The Krea 2 T2I adapter resolves `req.checkpoint` through a model registry: Turbo keeps
  8 steps / CFG 1.0 / euler/simple, Muse V4.5 uses 10 steps / CFG 1.0 / euler/beta, unknown
  checkpoints fall back to Turbo with a warning, and supported schedulers now include `beta`.
- Switching models in the Text-to-Image tool applies that model's recommended defaults (steps,
  CFG/guidance, sampler, scheduler). Flux-family requests now send the guidance slider value as
  `cfg`, and Krea 2 sends its fixed sampler/scheduler.
- Model catalog quantization detection maps `INT8-ConvRot` to `int8_convrot`; the catalog was
  regenerated with the new local diffusion model (231 entries).
- Docs updated for the second Krea 2 checkpoint (GENERATION_MODES, GENERATION_MODES_TREE,
  COMFYUI_INVENTORY); remaining Dutch working text in the touched docs was translated to English.
