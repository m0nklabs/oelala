### Added

- H3 sequences support single-scene regeneration: `POST /v2/h3/sequence/{id}/scenes/{idx}/regenerate` takes a new prompt plus the current reference media, regenerates only that scene with its persisted per-scene LoRAs and continuity settings, and re-stitches the sequence. The other scenes must be completed and the sequence must not be active.
- The Video/R2V sequence result card lets you edit a scene's prompt and regenerate that scene, resuming the sequence polling and showing errors inline.

### Changed

- The generation settings (`aspect_ratio`, `megapixels`, `quality_mode`, `steps`, `seed`, `model_variant`) are persisted in the sequence state so regeneration reuses the original settings.
- Backend version bumped to 1.0.7.
- No H3 worker image rebuild is required: backend/frontend only.
