### Added

- MiniMax-H3 reference-to-video now accepts up to 9 reference images, 3 reference videos and 3 reference audio clips (12 files total). Audio requires at least one visual reference, and video soundtracks count as `<Audio N>` references before standalone audio. The local and cloud adapters send the full media lists, and the RunPod worker saves each file by sniffing its media type and rewrites the workflow placeholders.
- Multi-scene H3 sequences via `POST /v2/h3/sequence` and `GET /v2/h3/sequence/{id}`: 2–8 scenes (`H3_SEQUENCE_MAX_SCENES`, default 8) with shared references and settings, per-scene 5–15s durations snapped to the 24fps 17k+5 grid, sequential generation through the normal H3 adapters, per-scene credit billing, and automatic server-side ffmpeg stitching.
- The Video/R2V tool gained a Single clip / Multi-scene sequence toggle, scene editor with per-scene duration and credit estimate, sequence progress polling, and stitched-video playback/download.

### Changed

- `imageio-ffmpeg==0.8.2` is now a web/API dependency so server-side stitching works on hosts without a system ffmpeg; an explicit `FFMPEG_BINARY` or system ffmpeg still takes precedence.
- Backend version bumped to 1.0.3.
- The MiniMax-H3 RunPod worker image must be rebuilt to deploy the multi-reference media handler.

### Fixed

- The one-active-sequence-per-user guard is now atomic (`create_if_no_active`), so concurrent sequence submissions cannot both start.
- Sequence scene storage reads verify the owner, keep the compound `users/{id}` storage bucket contract, and fall back to local outputs when object storage is unavailable.
- Local ComfyUI execution errors recorded in history now resolve as failed jobs, letting sequence scenes fail promptly instead of polling until timeout.
- `GenerationRouter` now enforces adapter reference-media limits (`max_input_images`, videos, audio and total) and the H3 visual-reference requirement before executing or deducting credits.
- Shared H3 reference payloads are capped at 256 MB encoded (`H3_REFERENCE_MAX_TOTAL_BYTES`) with a 190 MB raw-size frontend check; oversized sets fail before upload.
- The sequence runner sets `user_id` explicitly, accepts URL-only completed scene results, and preserves explicit failure status/error fields over stale job metadata.
- The worker media sniffer distinguishes ADTS AAC from MP3 and Matroska from WebM; the frontend restores the active/completed sequence from sessionStorage after a page refresh.
- `.gitleaks.toml` allowlists the `oelala_h3_sequence_id` sessionStorage field name, which Gitleaks otherwise reports as a generic API key.
- `H3SequenceStore` pruning clamps the finished-job slice so active sequences above `max_jobs` never keep stale finished records.
- The RunPod worker deletes the input media saved for each job after it finishes, preventing disk accumulation on warm workers; partial save failures clean up too.
- Sequence finalization is covered against the real `MediaService.upload` signature, and control validation errors during credit estimation now return HTTP 400 instead of 500.
- Sequence credit estimates and labels follow the configured local/cloud credit tiers; the local Windows-PC tier defaults to 0 credits.
- Audio-only MP4 uploads with a generic ISO-BMFF brand are saved as `.m4a`, and the worker's unknown-magic fallback now understands the plural `images`/`videos`/`audios` groups.
- Sequence creation preflights `find_ffmpeg_binary()` and returns HTTP 503 before dispatching or billing scenes when ffmpeg is unavailable.
- Added a local-adapter runner test proving `GenerationRouter` registers local H3 scene jobs in `active_jobs`.
- H3 R2V policy is runtime-configurable through validated `H3_*` env overrides (reference limits, frame grid, scene bounds, timeouts, store cap, default prompt and JSON credit tiers) and exposed at `GET /v2/h3/config`; the frontend consumes that payload instead of hardcoded limits. The local R2V tier defaults to 0 credits and cloud to 5/8/15.
- Sequence finalization now retries transient storage/upload failures (`H3_SEQUENCE_FINALIZE_ATTEMPTS`, `H3_SEQUENCE_FINALIZE_RETRY_SECONDS`), pre-loop failures leave no pending scenes behind, and the frontend clears transient poll errors on recovery and releases the form when a sequence is gone.
- Sequence scene requests now use the configured `H3_FPS` instead of a hardcoded 24 fps; `AdapterConstraints.max_total_input_bytes` lets the router reject oversized reference payloads before credits are checked or deducted.
- The sequence form disables mode switching while a submit is in flight and guards single-clip submission while a sequence is active; `GET /v2/h3/sequence/{id}` refreshes stored result signed URLs, ffmpeg preflight requires an executable, and data-URL extension parsing no longer copies the base64 payload.
- Legacy singular references are counted for list-capable adapters even when a configured type cap is 0; grid bounds are aligned before clamping in backend/frontend, the R2V workflow builders honor the configured frame step/offset, and sequence submit rechecks runtime reference limits after `/v2/h3/config` arrives. Finalize scene writes and temp cleanup run off the event loop.
- Reference-count checks apply only to adapters that declare `supports_reference_lists`, preserving the previous no-count behaviour for other adapters. `_submit_to_runpod` keeps `videos`/`audios` at the end of its signature so existing positional call sites stay compatible.
- V1 `post_audio_file` uploads no longer count as reference images (fixing `/generate-ltx2-i2v-async` rejection), the lowercase `/comfyui/output/` scene fallback resolves against the configured ComfyUI output root, and dispatched credits are recorded before a scene can fail.
