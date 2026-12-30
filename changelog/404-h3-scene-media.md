### Added

- H3 sequences support per-scene reference media: each scene can override the sequence-level reference images, videos and audio with its own lists (`null` inherits the shared list, `[]` explicitly removes that kind), normalized and validated with the same R2V limits (9 images / 3 videos / 3 audio / 12 total; audio requires a visual reference).
- The Video/R2V sequence editor has a compact per-scene media row with icon add buttons, removable media chips, My Creations picking, override/reset controls and count feedback. Regenerating a scene sends that scene's effective references (its own override or the shared set), and the regenerate guard considers the scene's effective visual references.

### Changed

- Sequence state stays media-free; the initial sequence run threads each scene's effective references to the adapter and credit estimate.
- Backend version bumped to 1.0.9.
- No H3 worker image rebuild is required: backend/frontend only.
