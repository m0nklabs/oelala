### Added
- Four video LoRAs staged in the canonical LoRA dirs and registered in
  `docs/lora_registry.yaml`:
  - `ltx/LTX2.3_reasoning_I2V_V3.safetensors` and
    `ltx/LTX2.3_reasoning_Sulphur-2_I2V_V4.safetensors` — MisticRain69's VBVR
    video-reasoning LoRAs for LTX 2.3 (rank 32 attention-only incl. audio and
    audio/video cross-attention; rank 128 attention-only respectively). These
    are prompt-adherence LoRAs: they make the model follow step-by-step prompts
    more literally and drift less, and they stack with motion/concept LoRAs.
  - `minimax-h3/H3_VBVR_Pro_attn_only.safetensors` — the same lineage for
    MiniMax-H3 (rank 16, attention-only: `qkv_proj` + `out_proj` over the 50
    blocks and the 2 `token_refiner` blocks, no MLP tensors).
  - `minimax-h3/HMNSFW-AIO-V2.5.safetensors` — HearmemanAI's all-in-one
    explicit-act LoRA (rank 16, MLP-only, so it does not overlap the VBVR
    attention weights when both are stacked).

### Changed
- Registry entries carry the verified file facts rather than only the model
  card text: every file was hash-checked against its published Civitai SHA256
  and its safetensors header read back (rank, target modules, training step and
  epoch, ai-toolkit version). The LTX v4 entry records that it was trained on
  the Sulphur 2 finetune base, so v3 is the better match for stock LTX 2.3.
- The two MiniMax-H3 entries record the licence position: the H3 Community
  License excludes the EU/UK/KR/US from its Applicable Territory and the
  VBVR-Pro SFT data is CC BY-NC 4.0, so the H3 VBVR LoRA (and the H3 base
  itself) must not ship in a commercial EU product. The LTX reasoning LoRAs
  are unaffected — the LTX-2 Community License has no territory exclusion and
  the earlier VBVR-Dataset is Apache-2.0.
