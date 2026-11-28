### Fixed
- **MiniMax-H3 I2V had no Advanced Settings, so no LoRA could be set.** The
  Image-to-Video tool rendered its advanced card only for LTX-2.3
  (`modelMode === 'ltx2'`), while the backend H3 cloud/local I2V adapters fully
  support LoRAs (single-stage, max 5, already sent as `req.loras`). The card
  now also renders for H3 cloud/local modes: Steps + Seed + the LoRA Stack
  (no CFG — H3 FL2VA has no guidance; turbo step counts stay governed by the
  Draft/Standard/Full sampling selector). LTX-2.3 keeps its Steps/CFG/Seed
  row. Verified in the browser with H3 Cloud selected: card, LoRA Stack and
  Add-LoRA flow render.
