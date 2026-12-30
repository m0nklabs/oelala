### Added

- H3 multi-scene sequences accept per-scene LoRA stacks: a scene's `loras` is `null` to inherit the sequence-level default, `[]` to explicitly disable LoRAs for that scene, or a list to override the default.
- The Video/R2V sequence editor shows each scene's LoRA state with an "Override for this scene" control (copies the global stack) and a collapsible per-scene LoRA editor; "Use default" resets the scene to inherit.

### Changed

- Backend version bumped to 1.0.5.
- No H3 worker image rebuild is required: backend/frontend only.
