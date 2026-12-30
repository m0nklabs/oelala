### Fixed
- Cloud MiniMax-H3 Reference-to-Video no longer fails with `Models missing on worker` for the official REF2VA workflow: the official REF2VA checkpoint and the ref2v 4-step turbo LoRA are now registered in the H3 worker's on-demand model registry, with model-catalog coverage.

### Added
- Video→Video now exposes the same MiniMax-H3 checkpoint dropdown as Text-to-Video and Image-to-Video (cloud mode), including the Eros REF2VA finetunes, defaulting to Eros v1.0 Ref.
