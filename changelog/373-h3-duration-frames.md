### Fixed
- MiniMax-H3 I2V/T2V payloads now derive frames from the selected duration at the fixed 24 fps on the 17k+5 grid (15s → 362f, 10s → 243f) instead of the stale saved 16 fps state (previously 15s sent 240f and snapped to 243f ≈ 10.1s). Non-H3 tools keep their duration × fps behavior.
