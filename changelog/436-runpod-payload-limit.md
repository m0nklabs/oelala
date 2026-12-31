### Fixed

- **RunPod submissions over the 10 MiB request-body limit** no longer fail with `500 Internal
  generation error`: `runpod_client` measures the job body and downscales/JPEG-re-encodes base64
  input images (EXIF orientation preserved, alpha flattened on white, longest edge <= 1536,
  quality ladder down to 512px/q70) until it fits, with `RUNPOD_MAX_REQUEST_BYTES` as an optional
  override. Small input images under a twentieth of the budget (~5%, min 64 KiB) are left
  untouched only when the rest of the body still fits (otherwise every image is shrunk);
  images above a 50 megapixel pixel budget are rejected before decode, and image processing runs
  off the event loop (`asyncio.to_thread`). Oversized videos/audio raise a clear
  `PayloadTooLargeError` that `/v2/generate` maps to HTTP 413; undecodable or invalid images
  raise `InvalidMediaError` and map to HTTP 400 with an actionable detail. Backend version bumped
  to 1.0.10. Evidence: issue #436.
