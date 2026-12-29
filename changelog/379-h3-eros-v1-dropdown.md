### Changed

- H3 model selection in Text-to-Video and Image-to-Video now uses a dropdown instead of five side-by-side model buttons.
- H3 Eros Max checkpoints upgraded to v1.0: hybrid 8-step Turbo int8 HQ, Ref2VA Orthfix Turbo int8 and Raw Ref2VA int8 non-turbo, with on-demand TenStrip downloads in the cloud worker.
- Backend version bumped to 1.0.2.

### Fixed

- Non-turbo H3 community variants now floor the step count at 20 so Raw Eros and DaSiWa are not undercooked by the hidden default.
