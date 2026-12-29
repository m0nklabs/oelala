### Fixed
- MiniMax-H3 I2V/T2V payloads now derive frames from the selected duration at the fixed 24 fps on the 17k+5 grid (15s → 362f, 10s → 243f) instead of the stale saved 16 fps state (previously 15s sent 240f and snapped to 243f ≈ 10.1s).
- MiniMax-H3 frames are clamped to the trained 124–362f range (durations above 15s clamp to 362f), non-finite inputs fall back to 124f and fractional frame counts round up safely; the H3 duration slider range is clamped to 5–15s in both tools with matching clamp-on-restore behavior. Non-H3 tools keep their duration × fps behavior and 3s minimum.
