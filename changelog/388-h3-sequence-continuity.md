### Added

- H3 multi-scene sequences can continue from the previous scene's last frame (`continue_from_previous_frame`): the runner extracts the final frame with ffmpeg and anchors it at frame 0 of the next scene through `MiniMaxH3AddGuide` in both R2V workflows, without consuming reference slots or credits.
- Sequence progress shows a dynamic ETA after the first scene (based on completed scene wall time and remaining frames), and the Video/R2V sequence editor uses a per-scene duration range slider with a continuity checkbox.

### Changed

- Backend version bumped to 1.0.4.
- No H3 worker image rebuild is required: `MiniMaxH3AddGuide` is already in the deployed worker image.
