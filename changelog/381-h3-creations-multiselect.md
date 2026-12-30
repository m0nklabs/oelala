### Fixed

- MiniMax-H3 Reference-to-Video can pick multiple reference images, videos and audio clips from My Creations in one selection. `MyMediaTool` gains an opt-in `multiSelect` mode with an **Add selected** action; the H3 tool opens it for each media type, picks are clamped to the remaining reference room before downloading, and each pick is converted with the correct per-kind MIME type instead of always being treated as video. Creations with unrecognized formats are rejected instead of being relabelled as a supported type.
