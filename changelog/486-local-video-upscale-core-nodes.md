### Fixed
- Local video upscale (`local-upscale-video`, used by `/v2/generate` and the `/upscale-video` V1 wrapper) now queues a workflow built only from ComfyUI core nodes (`LoadVideo` → `GetVideoComponents` → `ImageUpscaleWithModel` after `UpscaleModelLoader` → `CreateVideo` → `SaveVideo`) instead of VideoHelperSuite nodes (`VHS_LoadVideo`/`VHS_VideoCombine`), which local ComfyUI 0.47 does not install. The graph keeps the source fps and audio on the mp4/h264 output (CRF 19) and the `upscaled_<hex>` filename prefix.
- `UPSCALE_MODELS` and the default model fallback now reference the installed `RealESRGAN_x4plus.pth` instead of the missing `realesrgan-x4plus.pth`, so the balanced (default) preset passes `UpscaleModelLoader` validation.
- `ComfyUIClient.queue_prompt()` raises a `RuntimeError` carrying ComfyUI's prompt-validation details (missing node types, value-not-in-list node errors) when called with `raise_on_error=True`; the video upscale adapter uses it so queue failures surface the real cause instead of a generic error. Callers that do not pass the flag keep the historical `None` return.
- The progress monitor now classifies history `images` entries with video extensions as videos, so `SaveVideo` outputs auto-upload with the correct media type.

### Changed
- The video upscale `quality` preset (SeedVR2) fails fast with a clear validation error before queueing because the adapter is not wired to the core SeedVR2 graph yet (follow-up issue #490). `fast` and `balanced` keep their existing presets and credit costs.
