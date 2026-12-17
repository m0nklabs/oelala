### Fixed

- `generation/lora_utils.py` resolved its LoRA directory by hand, so it honoured `LORA_DIR` but
  ignored `COMFYUI_LORAS_DIR` and `COMFYUI_DIR` — the two overrides `project_paths` already
  understands for the same directory. A deployment could point the LoRA library somewhere else and
  only half the backend would follow; the mismatch surfaced as a test that passed in a plain shell
  and failed whenever `COMFYUI_LORAS_DIR` was exported.
- It now resolves through `project_paths.comfyui_loras_dir()`, the same helper `comfyui_output_dir()`
  and friends use, with `LORA_DIR` keeping priority as the lora-specific switch. The default is
  unchanged (the checkout's own `ComfyUI/models/loras`), verified with a non-default value for each
  of the three variables.
