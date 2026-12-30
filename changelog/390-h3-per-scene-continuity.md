### Added

- H3 multi-scene sequences accept per-scene frame continuity: a scene's `continue_from_previous_frame` is `null` to inherit the sequence-level default, or `true`/`false` to override it for that scene. The first scene has no previous frame and is always unguided.
- The Video/R2V sequence editor shows a per-scene continuity checkbox for scenes 2+ (effective value, inherit/override behavior and a "Use default" reset) while the global checkbox stays the default for all scenes.

### Changed

- Backend version bumped to 1.0.6.
- No H3 worker image rebuild is required: backend/frontend only.
