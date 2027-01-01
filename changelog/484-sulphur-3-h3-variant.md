### Added

- **MiniMax-H3 Sulphur-3 cloud variant:** added `sulphur` (`s3.safetensors`, 40.23 GB, 80 GB workers)
  and `sulphur_w4a8` (`s3_w4a8.safetensors`, 11.43 GB lower-VRAM quant, 48 GB workers) to the
  RunPod H3 worker registry, `MINIMAX_H3_VARIANTS`, and the T2V/I2V model selectors. Both are
  non-turbo full-step (20 steps) FL2VA checkpoints; Reference-to-Video keeps trained Ref2VA
  checkpoints (`s3_ref2va.safetensors` is untrained and not offered). Regenerated the model
  catalog. Operator follow-up: rebuild/deploy the RunPod H3 worker image before jobs can
  download the new checkpoints.
