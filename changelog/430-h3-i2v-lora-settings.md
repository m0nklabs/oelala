### Fixed
- MiniMax-H3 in the Image to Video tool again shows its settings section: Sampling Steps (8–50, default 20), Seed, and the single-stage LoRA Stack (up to 5 LoRAs, strength 0–2, minimax-h3 category only) with the cloud/local download note. Selected H3 LoRAs are sent in the generate payload again.

### Added
- Regression tests for the restored H3 settings: minimax-h3 LoRA filtering, LoRA/steps in the submit payload, the five-LoRA cap, and the LTX mode not showing the H3 block.
