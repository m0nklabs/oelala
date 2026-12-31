### Fixed

- **RunPod submissions over the 10 MiB request-body limit** no longer fail with `500 Internal
  generation error`: `runpod_client` measures the job body and downscales/JPEG-re-encodes base64
  input images (EXIF orientation preserved, alpha flattened on white, longest edge <= 1536,
  quality ladder down to 512px/q70) until it fits, with `RUNPOD_MAX_REQUEST_BYTES` as an optional
  override. Oversized videos/audio and undecodable images raise a clear `PayloadTooLargeError`,
  which `/v2/generate` maps to HTTP 413 with an actionable detail. Backend version bumped to
  1.0.10. Evidence: issue #436.
