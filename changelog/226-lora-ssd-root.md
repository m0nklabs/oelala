### Changed

- The LoRA SSD root is configurable instead of hardcoded. `LORA_SSD_DIR` (the name
  `generation/lora_utils.py` already honoured) and `OELALA_LORA_SSD_DIR` both go through the same
  seam as every other path key, so a blank value counts as unset and a relative one is refused
  with a warning. Unset keeps the historical `/mnt/ssd/loras`, which is outside the checkout on
  purpose — the Wan library lives on its own volume.

### Fixed

- Four hardcoded `/mnt/ssd/loras` literals are gone from `src/backend`: two in `app.py`
  (`LORA_DIR` and the discovery candidate), one in `generation/lora_utils.py` and one in
  `lora_scanner.py`. The inventory in #226 counted 17 in `app.py` and 26 across `src/backend`;
  measured on `main` at 2026-12-03 the real remainder was four, all of them this one path.
