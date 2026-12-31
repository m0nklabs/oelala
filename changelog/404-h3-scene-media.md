### Added

- H3 sequences support per-scene reference media: each scene can override the sequence-level reference images, videos and audio with its own lists (`null` inherits the shared list, `[]` explicitly removes that kind), normalized and validated with the same R2V limits (9 images / 3 videos / 3 audio / 12 total; audio requires a visual reference).
- The Video/R2V sequence editor has a compact per-scene media row with icon add buttons, removable media chips, My Creations picking, override/reset controls and count feedback. Regenerating a scene sends that scene's effective references (its own override or the shared set), and the regenerate guard considers the scene's effective visual references.

### Changed

- Sequence state stays media-free; the initial sequence run threads each scene's effective references to the adapter and credit estimate.
- No H3 worker image rebuild is required: backend/frontend only.

### Fixed

- My Creations picks for a scene's media override re-resolve the target scene by id after the download wait: removing scenes or resetting the target to shared references while a creation loads no longer attaches the media to another scene, and the pick reports when it was not added.
- Sequence per-scene media lookups map submitted editor scenes by id, so shortening the editor list cannot shift another scene's override, and the sequence result card shows a restored-sequence notice to re-add shared or per-scene references before regenerating after a page refresh.
- A batch of My Creations picks for one scene accumulates per-kind limit/format messages so a later kind that fits cannot clear an earlier rejection, and download warnings are appended without clobbering them.
- Legacy singular `input_video` / `input_audio` aliases on a sequence scene now override that reference kind for the scene instead of being appended to the inherited shared list.
- Sequences whose scenes all override their own media are accepted without shared references: the shared set is limit-checked without the visual requirement, which is enforced on each scene's effective references, and the frontend sequence guard counts per-scene overrides.
- A sequence request's combined reference payload (shared set plus all per-scene overrides) shares the existing `H3_REFERENCE_MAX_TOTAL_BYTES` budget, bounding request size amplification.
- Regeneration resolves a scene's submitted override from a snapshot when its editor row was removed, instead of silently falling back to the shared references.
- Sequence submit sends per-scene media kinds only when their list differs from the shared references (copied shared kinds stay inherited), and sends shared kinds only when at least one scene inherits them, so unused or duplicated media is not shipped or charged against the request budget.
- Sequence submit pre-checks the combined encoded size of the shared and per-scene reference media against the backend `H3_REFERENCE_MAX_TOTAL_BYTES` budget before reading files, surfacing oversized requests locally instead of as a late HTTP 400.
- MyMediaTool now lets an explicit `filter` prop win over the stored `oelala_media_type_filter` preference (the stored value still applies when no filter is passed), so the scene picker's all-media filter is not overridden by a previously saved type.
- Sequence submit stays enabled while at least one scene has a visual reference so the validation can name the specific scene that still needs media instead of only disabling the button.
