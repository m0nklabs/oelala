### Fixed

- The factory's `guardian_client_fn` for the image/video caption adapters now returns a real Guardian vision caption client when `GUARDIAN_BASE_URL` (or `GUARDIAN_BASE`) is configured, instead of passing the configured URL string as the callable's result (which raised `TypeError` in `_get_guardian()`) or a placeholder error. A missing Guardian base URL still raises the actionable configuration error at call time.

### Added

- `GuardianCaptionClient` in `src/backend/generation/guardian_caption.py` implements `caption_image` and `caption_video` over Guardian's OpenAI-compatible multimodal `/v1/chat/completions` API. It resolves the base URL, `GUARDIAN_API_KEY` and vision model (`VISION_MODEL` / Admin AI settings through `ai_settings`), frees ComfyUI VRAM through `guardian_client`, samples video frames with ffmpeg, keeps the API key server-side and never logs it, and uses no hardcoded hosts or model ids.
