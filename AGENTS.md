# AGENTS.md — OELALA

> Canonical AI-agent context for this repo. Read first.
> Claude Code: `CLAUDE.md` → here. Goose: `.goosehints` → here. Copilot: `.github/copilot-instructions.md` (Copilot-native, references this).
> Sync to tool-natives with `scripts/sync-agent-docs.sh`. This file is the source of truth.

## What this is

Hybrid AI-media platform (image/video/audio generation, NSFW-capable). **Actively developed**
despite root `README.md` claiming "Deprecated Repository" — that README is a **deliberate privacy
decoy** for the public GitHub repo. Do NOT "fix" or expand it. Internal `docs/*` are the real
source of truth.

## Stack

- **Backend** — Python 3 + FastAPI in `src/backend/` (entry `app.py`, port 7998). Orchestration in
  `comfyui_client.py`, `runpod_client.py`, `job_queue.py`. Deps pinned in `requirements.txt`
  (torch 2.12, transformers 5.8).
- **Frontend** — React 18 + Vite 7, **JSX only** (67 `.jsx`, 0 `.tsx`) in `src/frontend/src/`
  (port 5174). Supabase, Sentry, Recharts. Always use `apiFetch()` from `utils/api.ts`, never raw `fetch()`.
- **Execution / compute** — modular *compute backends*, each a configurable source that can run
  certain model families. The backend inventory (see `src/backend/generation/compute_backends.py` +
  `compute_backends.json`, editable via the Admin panel → "Compute") is the **source of truth**;
  the `COMPUTE_NODE_*` env schema in `.env` is only the fresh-install fallback. Backend types are an
  extensible enum: `comfyui` (any hosted/desktop ComfyUI reachable by `base_url`) and `runpod`
  (serverless container submitted via the RunPod client):
  - **ai-kvm2 local ComfyUI** — `localhost:8188` (default client, workflows in `workflows/`,
    models in `ComfyUI/models/`), DisTorch2 multi-GPU alloc `cuda:0,10gb;cuda:1,15gb;cpu,*` with
    **RTX 3060 first**. Managed by systemd `comfyui`; **`always_on`** (monifuse must not idle-stop it).
  - **Second ComfyUI server** (e.g. a Windows-PC) — hosts local MiniMax-H3; resolved purely through
    the inventory like any other `comfyui` backend (no bespoke `get_windows_comfyui_client`).
  - **RunPod cloud** — headless = a container with an ephemeral ComfyUI server (LTX-2.3,
    MiniMax-H3, Qwen I2I). Submit via `submit_to_runpod_fn`. (Wan 2.2 retired 2026-10-01;
    its LoRAs stay parked on disk for a possible future open-weight "Wan 3".)
  Adapters live in `src/backend/generation/adapters/{cloud,local}/`; the registry + router resolve
  the enabled backend per request by model-family capability.
- **Storage** — MinIO (S3). Canonical dirs: `media/generated/`, `ComfyUI/output/`, `uploads/`.
- **DB / monetization** — Supabase/PostgreSQL; Stripe credits.
- **Tests / lint** — pytest (`tests/`, GPU in `tests/gpu/` on self-hosted runner `oelala-gpu`); ruff on `src/`.

## Critical rules

1. **Changelog**: every PR adds a fragment in `changelog/{NNN}-{desc}.md` (`### Added/Fixed/Changed`).
   NEVER edit root `CHANGELOG.md` directly — `scripts/merge_changelog.py` merges on release.
2. **Services via systemd only** (`oelala-backend`, `oelala-frontend`, `comfyui`, `minio`). NEVER run
   `npm run dev`, `uvicorn`, or `python main.py` manually.
3. **Frigate HANDS OFF** — security cameras, 24/7. Read-only (`/home/flip/frigate/config/`). Never
   "fix" its ffmpeg GPU usage.
4. **Media storage**: use only canonical dirs (see Stack). Never create new output dirs. Follow
   naming conventions (`oelala_t2v_{date}_{time}_{idx}.mp4`, etc.).
5. **Secrets**: never commit keys/credentials; use env vars + `.env.example`. Don't log sensitive values.
6. **No hardcoded addresses/config**: never put private IPs, ports, hostnames, or environment-specific
   values directly in committed code — **including tests and docs**. Read them from env/config
   (`.env`, `.env.example`, `compute_backends.json`). A hardcoded real address in any committed file
   is treated as a bug and must be replaced with an env placeholder or a generic dummy (`_.test.invalid`).
7. **Language**: artifacts (docs/comments/commits) in **English**; chat with the user in **Dutch**.
8. **Log integrity**: logs are historical — never rewrite/delete/trim old entries; only append.
9. **Docs**: don't delete/prune docs. Keep `docs/GENERATION_MODES_TREE.md` current after successful
   generation runs. LoRA metadata lives in `docs/lora_registry.yaml`.
10. **Tests**: run relevant lint/tests before claiming fixed; add/extend tests for changed behavior.
    GPU-affecting work adds tests under `tests/gpu/`.
11. **GPU venv**: use canonical `/home/flip/venvs/gpu` (symlink); don't create heavy project `.venv`s.
12. **Scope**: smallest correct change; follow existing patterns; don't reformat unrelated files.
13. **Loop device / debug code**: add debug logging with emoji prefixes (🐛🔍⚠️❌✅) and timestamps
    on every log line.

## Skills

When touching an area, read its detail-skill:
- Changelog fragments → `@docs/skills/changelog.md`
- ComfyUI workflows / generation modes → `@docs/skills/comfyui-generation.md`

## Available agents

- No repo-local Copilot agents — removed by design (`.github/instructions/*.instructions.md` holds
  domain scoping; PR review runs through `.github/workflows/pr-piet.yml`).

## References

- Detailed operational rules: `@.github/copilot-instructions.md` (Copilot-native, source of the
  critical rules above; also covers MinIO, Cloudflare/CORS, RunPod endpoints, DisTorch2).
- Architecture: `docs/ARCHITECTURE.md`; model inventory: `docs/COMFYUI_INVENTORY.md`.
- Model catalog: `docs/model_catalog.yaml` (generated `docs/MODEL_CATALOG.md`) — every component
  ComfyUI can load plus where it lives (local, Windows-PC, RunPod worker, HF mirrors, Civitai);
  regenerate with `scripts/build_model_catalog.py`, verify drift with `--check`.
- H3 prompt scene roll: `src/backend/generation/prompt_scene.py` + `h3_scene_vocab.json`
  (vocabulary and stage/foley guards; re-extract with `scripts/extract_h3_scene_vocab.py`).
- H3 Prompt Writer: vendored under `src/backend/generation/prompt_writer/` from
  `m0nklabs/ComfyUI-MiniMaxH3-Prompt-Writer` (Writer core 0.5.2, MIT; guides from
  `MiniMaxAI/MiniMax-H3`). Oelala owns it: update by re-vendoring and verifying the
  guide hashes, never by a runtime fetch/import — see `docs/PROMPT_WRITER_PROVENANCE.md`.
- Compute backends inventory: `src/backend/generation/compute_backends.py` + `compute_backends.json`; admin UI under the Admin panel → "Compute".
- Todo list: `docs/TODO_LIST.md`.

## Learned lessons

- **Queue/cloud visibility invariant**: the dashboard `/comfyui/queue` route is the sole job view
  for `QueueIndicator` and `ProgressTracker`; cloud (RunPod), training and remote-backend jobs must
  stay visible even when local ComfyUI is idle-stopped/asleep. A failed or non-200/malformed local
  ComfyUI queue poll (e.g. wake-proxy 503 `comfy_not_running`, connection error) must degrade to an
  empty local queue and still return HTTP 200 with cloud/tracked jobs — never 502 the whole route.
  Local ComfyUI availability is reported separately by `/health`. Evidence: issue #370, PR #371
  (2026-12-29: five RunPod cloud jobs went invisible while the route 502'd; issue #370 recorded the
  first three at filing time, two more were submitted before the live fix).
- **MiniMax-H3 frame invariant**: H3 payload frames must come from the selected duration on the
  fixed 24fps grid via the shared `h3FramesForDuration(duration)` helper in
  `src/frontend/src/utils/h3Frames.js` (snaps on the 24fps 17k+5 grid via `snapH3Frames`, clamps
  to the 124-frame minimum, and drives duration display too), never from the hidden/default `fps`
  state (16) that both I2V and T2V used before forcing `fps=24`. H3 minimum duration is 5s; the
  range is ~124–362 frames at 24fps (~5.2–15.1s), 15s → 362 frames, 10s → 243 frames. I2V and T2V
  share the helper. Evidence: issue #372, PR #373 (2026-12-29: selecting 15s produced a ~10s video
  because 15×16=240 snapped to 243 frames).
- **Cloud job refund invariant**: cloud job tracking must persist the deducted credit amount/cost
  (`credits_required`) on `active_jobs` before dispatch returns so every failure, cancellation,
  timeout and expiry refund path can refund exactly what was charged. `_refund_cloud_job_credits()`
  silently skips at debug level when the field is missing. Evidence: issue #375, PR #376
  (2026-12-29: a 15-credit MiniMax-H3 cloud job was cancelled with no refund).
- **Cloud refund reconciliation invariant**: a transient refund failure must not lose credits or
  double-credit. Keep terminal-failed cloud jobs with `credits_required > 0` and no
  `_credit_refunded` flag in `active_jobs` and `cloud_jobs.json` until the refund succeeds; skip
  cleanup/dismissal while they are pending, and check `CreditManager.has_refund_transaction()` for
  the job's `reference_id` before retrying `manager.refund()` so an applied-but-unacknowledged
  refund is never issued twice. Evidence: issue #377.
  - **H3 cloud model registry invariant**: every H3 `model_variant` must exist in
  `MINIMAX_H3_VARIANTS` (`src/backend/comfyui_client.py`), the worker `MINIMAX_H3_MODELS`
  registry (`deploy/runpod-minimax-h3/handler.py`), and the frontend `H3_VARIANTS` list in both
  T2V and I2V tools; the worker image must be rebuilt and deployed for new on-demand files.
  Eros Max v1.0's 8-step Turbo files are designed for 8 steps (Standard); Draft stays 4 steps.
  FL2VA-only finetunes (e.g. Sulphur-3 `s3.safetensors`/`s3_w4a8.safetensors`) must not be
  offered for Reference-to-Video: `MINIMAX_H3_VARIANTS` is shared by the T2V/I2V and R2V
  builders, so mark them `supports_r2v: False` (the R2V builder rejects them) and keep them out
  of `VideoToVideoTool.jsx`'s `H3_VARIANTS`; never register an untrained `*_ref2va` sibling.
  Evidence: Sulphur-3 variant addition (issue #484).
  CivitAI paid-access versions redirect to the model page (HTTP 307) instead of the file even
  with the worker token — verify access before adding a variant. The worker image installs
  unpinned `huggingface_hub`; `hf_hub_download` no longer accepts `local_dir_use_symlinks`
    (verified with 2.8.0), so keep the current call signature when rebuilding the image.
    Evidence: Eros Max v1.0 upgrade, 2026-12-29.
  - **H3 reference and sequence invariant**: shared reference limits are 9 images, 3 videos,
    3 audio clips and 12 files total, with audio requiring at least one visual reference; video
    soundtracks count as `<Audio N>` before standalone audio, and the cloud worker replaces the
    extension-bearing `r2v_*` placeholders by sniffing the media magic bytes. Multi-scene
    sequences reuse the normal H3 R2V adapters and existing job/credit tracking: 2–8 scenes
    (`H3_SEQUENCE_MAX_SCENES`, min 2), per-scene 5–15s snapped to the 24fps 17k+5 grid
    (124–362f), per-scene billing, then one server-side ffmpeg concat stitch. Server-side
    stitching needs `imageio-ffmpeg` (in `requirements-web.txt`) or `FFMPEG_BINARY`. Sequence
    state is persisted without media, so active sequences are marked failed on backend restart;
    don't add a second polling path around `_local_completed_cache` / `_cloud_completed_cache` /
    `active_jobs`. Serialize the one-active-sequence guard through
    `H3SequenceStore.create_if_no_active` (a check before an `await` is not atomic), and treat
    ComfyUI history execution errors as failed local results so sequence scenes fail promptly.
    Storage paths keep the compound `users/{id}` bucket (resolved by `StorageClient._resolve`),
    verify ownership, and fall back to the local output when storage reads fail.
    `GenerationRouter.validate_controls` enforces the adapter's input-media limits and
    `requires_visual_reference` before execute/deduct; shared references are capped by
    `H3_REFERENCE_MAX_TOTAL_BYTES` (256 MB encoded default) with a matching frontend raw-size
    check. The worker sniffs ADTS AAC layer bits and Matroska/WebM DocType rather than trusting
    the MP3/WebM defaults, and the frontend restores the current sequence id from
    sessionStorage after a refresh. `_prune_locked` clamps the finished slice to zero so active
    jobs above `max_jobs` cannot retain finished ones. The worker deletes saved input media in
      its handler `finally` block (warm workers), sequence finalization is tested against the real
      `MediaService.upload` signature, control-validation `ValueError` maps to HTTP 400, and the
      frontend renders the effective configured credit tiers. Sequence creation preflights ffmpeg (503 before
      billing), the worker sniffs audio-only MP4 as `.m4a` and normalizes plural kind keys, and a
      runner test covers local-adapter job registration through `GenerationRouter`.
      All H3 policy values from this feature live in `generation/h3_config.py` (env overrides,
      validated, exposed at `GET /v2/h3/config`): reference limits, frame grid, scene bounds,
      timeouts, finalize retry policy, store cap and the JSON credit tiers. Local R2V defaults
      to 0 credits and cloud to 5/8/15. Finalize retries transient storage errors, pre-loop
      failures cancel pending scenes, and the frontend sequence poll clears its error on
      recovery and releases a 404 sequence. Sequence scenes use `get_h3_config().fps`; the router
      enforces `max_total_input_bytes` before credits, GET re-signs stored sequence result URLs,
        and ffmpeg preflight requires an executable. R2V `input_types` is an auto-match hint only;
        explicit `adapter_hint` dispatch with audio is covered through the real router. List-capable
        adapters count legacy singular references even when a type cap is 0; grid bounds are
        aligned before clamping and passed to the R2V workflow builders; finalize writes/cleanup
        run off the event loop; sequence submit rechecks runtime reference limits. Reference-count
        checks apply only to adapters with `supports_reference_lists`; `_submit_to_runpod` keeps
        `videos`/`audios` after `endpoint_id` for positional compatibility.
        My Creations reference picks use `MyMediaTool`'s opt-in `multiSelect` +
        `onSelectItems` mode for images, videos and audio; `creationMimeType` must derive the
        MIME type per kind from the real source filename (not the display fallback) before
        `addReferences`, use own-property extension lookups, and clamp picks to the remaining room
        before downloading; invalid picks do not consume room, the fetch loop re-checks the pick
        ticket each iteration, and unrecognized formats return null and are skipped rather than
        relabelled. Multi-select picker keys are filenames, not list positions, so search/filter
        changes cannot remap a selection; the media-type dropdown is disabled in picker mode and
        `creationKindFor` accepts MIME strings plus filename-extension fallback. Oversized picks are
        skipped per file before counting room, and the
        known `item.size` is checked against the remaining raw-byte budget before fetching;
        the loop recomputes room and bytes from `referencesRef.current` each iteration because
        the reference list stays editable while a pick is downloading.
        The `pendingImport` hand-off must dedupe by object identity because config updates
        recreate its callbacks. Serving a new frontend chunk is not proof the GUI picker works:
        test the actual browser flow, not only build/chunk markers.
        Cloud R2V jobs also require every workflow model to be registered in the worker's
        `MINIMAX_H3_MODELS`: the official REF2VA checkpoint
        (`minimax_h3_ref2va_pruned_int8_convrot.safetensors`) and the ref2v 4-step turbo LoRA
        (`minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors`) were missing, and
        `ensure_workflow_models()` silently skips unregistered names, so jobs failed at
        `verify_workflow_models()` with "Models missing on worker". Video→Video now exposes the
        same H3 checkpoint dropdown as T2V/I2V (cloud only) because the official weights are not
        NSFW-capable; the default is the Eros REF2VA turbo checkpoint.
      `post_audio_file` is not a generation reference in
      `v1_compat`, the lowercase `/comfyui/output/` fallback resolves under the configured
      `COMFYUI_OUTPUT_DIR`, and sequence credits are recorded at dispatch so failures report
      what was charged.
    Evidence: H3 reference inputs + sequence feature, 2026-12-29.

- **Frontend production build env**: `src/frontend/.env.production` is untracked and Vite inlines
  `VITE_SUPABASE_URL`/`VITE_SUPABASE_ANON_KEY`/`VITE_SENTRY_DSN` at build time. Building the
  frontend dist from a fresh worktree without that file produces a bundle that disables auth
  ("Supabase credentials not configured") and drops Sentry; build from the production checkout
  that holds `.env.production` (or supply equivalent build-time env) and confirm the built dist
  assets contain `supabase.co` (grep `dist/assets/*.js`; a vendor chunk may hold it) before
  deploying. Evidence: PR #381 production deploy, 2026-12-30.

- **H3 worker image build**: the base image's apt `cryptography 41.0.7` has no pip RECORD,
  so unpinned newer `runpod` (requiring `cryptography>=50.0.2`) fails the Docker build with
  `uninstall-no-record-file`. Install a pinned pip `cryptography` with `--ignore-installed`
  first and pin `runpod`/`requests`/`httpx`/`huggingface_hub` to the known-good runtime
  versions in `deploy/runpod-minimax-h3/Dockerfile`. Evidence: PR #383 worker image deploy,
  2026-12-30.

- **H3 worker startup verification**: the worker image can build and its handler compile
  while ComfyUI still fails at startup. `requirements.txt` now pins torch 2.16.0 and
  transformers 5.27.1, which requires `huggingface-hub>=2.4.0,<3.0`; the older
  `huggingface_hub==1.33.0` pin made `from transformers import CLIPTokenizer` fail. After
  changing the worker image, verify `import transformers; from transformers import
  CLIPTokenizer` and start ComfyUI in the image (not just handler compile). Evidence:
  2026-12-30 H3 worker regression, image 20261230-121200.

- **H3 sequence continuity and ETA**: anchor the previous scene's last frame at frame 0 with
  `MiniMaxH3AddGuide` after the R2V conditioning node (positive from node 5 slot 0, latent from
  node 5 slot 1, video VAE node 3), rewire `BasicGuider.conditioning` to the guide node, and
  keep the sampler latent on `["5",1]`; allocate the guide node id after merging `extra_nodes`.
  Extract the exact final frame with `ffmpeg -sseof -1 -i <video> -vf reverse -frames:v 1 ...`
  (the common `-sseof -0.1 -frames:v 1` form returns an earlier frame). Sequence ETA is computed
  on GET from completed scenes' `generation_seconds`/`frames`, subtracting elapsed time for the
  queued/running scene; the duration slider renders only the selected value, so frontend tests
  asserting another duration must move the slider first. Evidence: PR #388, 2026-12-30.

- **H3 per-scene LoRAs**: a scene's `loras` field is tri-state — `None` inherits the
  sequence-level `H3SequenceRequest.loras` default, `[]` explicitly disables LoRAs for that
  scene, and a list overrides the default. Resolve it with an `is None` check, never
  truthiness (`[]` is falsy and would silently inherit). `validate_h3_sequence_request` persists
  the per-scene list (or `None`), and `new_sequence_state` persists the top-level default.
  Per-scene LoRAs flow through `_h3_sequence_scene_request` for both the estimate and the
  runner; `GenerationRouter.filter_loras` trims excess entries to `max_loras` (no 400).
  Evidence: PR #389, 2026-12-30.

- **H3 per-scene frame continuity**: a scene's `continue_from_previous_frame` is tri-state —
  `None` inherits the sequence-level `H3SequenceRequest.continue_from_previous_frame` default,
  and `True`/`False` override it for that scene. The first scene has no previous frame, so
  `validate_h3_sequence_request` normalizes its stored value to `None`; the runner applies the
  guide only for `idx > 0` and resolves the value with an `is None` check (legacy state without
  the key inherits the sequence default). `guide_from_previous_scene` records what actually ran.
  Evidence: PR #390, 2026-12-30.

- **H3 sequence single-scene regeneration**:
  `POST /v2/h3/sequence/{id}/scenes/{idx}/regenerate` regenerates one scene with a new prompt
  and re-stitches the sequence. The persisted state is media-free, so the client resends the
  references; allow it only when the sequence is not active and every other scene is completed.
  `_run_h3_sequence_scene` is shared with the full runner so the state machine, credit recording
  and timing stay identical; `_h3_sequence_stitch_and_complete` re-stitches with
  `idempotency_key=sequence_id`, overwriting the final storage object. The generation settings
  (`aspect_ratio`, `megapixels`, `quality_mode`, `steps`, `seed`, `model_variant`) are persisted
  in `new_sequence_state` for legacy-safe regeneration.
  Evidence: PR #391, 2026-12-30.

- **H3 per-scene reference media**: a scene's `input_images`/`input_videos`/`input_audios` are
  tri-state per field — `None` inherits the sequence-level list, a list overrides that kind for
  the scene (`[]` explicitly uses none). Resolve the effective set with
  `resolve_h3_sequence_scene_references` (normalizes and enforces the R2V limits and visual
  requirement on the effective set); validate it per scene in `validate_h3_sequence_request`
  (the shared set is limit-checked with `require_visual=False`, so all-override sequences without
  shared media are valid), and resolve it again in `_run_h3_sequence` and
  `_h3_sequence_estimate_credits`. The combined request payload (shared set plus all per-scene
  supplied media) is capped at `H3_REFERENCE_MAX_TOTAL_BYTES`. Never persist references in
  sequence state: regeneration still takes the client's resupplied effective references. The
  frontend omits per-scene fields for inheriting scenes, copies the shared media on override,
  snapshots submitted overrides for regeneration after editor rows are removed, sends a
  per-scene kind only when its list differs from the shared list (sending shared kinds only
  when a scene inherits them), pre-checks the combined encoded reference budget, and guards
  submit and regeneration with the scene's effective references. MyMediaTool lets an explicit
  `filter` prop win over the stored media-type preference; only an unfiltered view restores it.
  Evidence: PR #404, 2026-12-30.
- **Parameters panel resize**: the Dashboard Parameters panel width is applied through the
  `--parameters-panel-width` CSS custom property on `.controls-panel`, never an inline `width`,
  so the collapsed 48px rail and the mobile `width: 100%` overlay keep precedence; the tablet
  breakpoint must also read the variable. Resizing is a desktop/tablet ARIA separator clamped to
  320–720px and at most 60vw, persisted in `localStorage` under `oelala_parameters_panel_width`;
  pointer-drag listeners live on `window` and the raw preference is kept when the viewport
  reclamps the effective width. Evidence: issue #397, PR #398, 2026-12-30.
- **Compact parameters pattern**: dashboard parameter controls use `CompactControls`
  (`CompactIconButton`, `CompactCard`, `CompactField`) and `.compact-*` CSS. Icon-only actions
  keep an explicit `aria-label` (never hover text alone) plus a `title`/InfoTooltip, long
  explanations move into card tooltips while primary actions stay visibly labelled, and the
  mobile breakpoint keeps icon/drop/disclosure touch targets at 44px. `InfoTooltip` is
  focusable, exposes its content via `aria-describedby`, and closes on Escape. Evidence:
  issue #402, 2026-12-31.

- **Directory listing errors**: `os.scandir()` can raise `OSError` while advancing the iterator,
  not only when opening it. Guard the iteration too (for example via
  `_scandir_paths(..., on_error=...)` in `scripts/audit_legacy_references.py`) and record a
  `NOT audited` status note so the audit exits 6 instead of crashing; cover it with a
  mid-iteration failing iterator. Evidence: issue #354.

- **Link-chain shortcut**: `_link_hits()` in `scripts/audit_legacy_references.py` skips the
  `_link_chain()` walk only when the path resolves to its lexical spelling, is not itself a
  symlink (a loop keeps `target` set) and has no `..` component — the kernel follows an earlier
  link before `..` while `abspath()` collapses it, so `alias/../file` can still traverse the
  tree. Evidence: issue #364. CI's Backend job runs Python 3.12 while the local backend venv is
  3.14: 3.12 `resolve()` raises on a symlink loop and `_link_hits()` reports "could not be
  resolved; NOT audited", whereas 3.14 returns the looped path and the chain walk hits the
  traversal bound — tests pinning loop notes must accept both NOT-audited explanations.
- **Duplicate OpenCV distributions**: `opencv-python` and `opencv-python-headless` (and the
  contrib variants) all install the same `cv2` module, so pinning two in one requirements file
  makes the effective build depend on installation order. `requirements.txt` keeps only
  `opencv-python-headless`; `tests/test_requirements_opencv.py` guards the contract. Evidence:
  issue #385.
- **Deferred symlink sizing has one stat owner**: `report_model_usage._describe_weight(...,
  defer_symlink_sizes=True)` must not stat a symlink target (the entry carries size 0); the
  single target stat and unreadable-target warning belong to `_linked_target_size`. Statting
  eagerly and again in the deferred pass double-counts stats and emits duplicate warnings.
  Tests counting `Path.stat` must count only script frames: CPython 3.12's `Path.resolve()`
  calls `p.stat()` internally (3.14 does not), which made a raw count 3 instead of 1 in CI;
  compare canonical paths too (a symlinked tmp dir resolves elsewhere).
  Evidence: issue #342.
- **Behind-the-links sizes dedupe hard links by inode**: `report_model_usage._tree_size` and the
  symlink-target claim helpers must key counted regular files by `(st_dev, st_ino)` (resolved
  path only when `st_ino == 0`), the same identity `classify` uses for reclaim totals. Hard
  links behind a linked directory resolve to distinct paths and otherwise double the
  informational behind-the-links figure; keep the shared seen-set keys consistent across
  `_tree_size`, `_linked_target_size` and `_claim_symlink_size`. Evidence: issue #341.
- **Shared git-config origins**: `scan_git_config_semantics()` sees system/global config for
  every repository, and its local config origin is the literal `file:.git/config` in every
  checkout. `scan_repos()` shares `seen_origins` as origin-scoped finding fingerprints (origin
  path + hit file, line, text and status), so identical hits are reported once while every
  repository's local config and repo-relative resolutions (e.g. relative `core.hooksPath`)
  still run and report their own hits; repeated matching lines in one hook stay distinct.
  Evidence: issue #333.
- **Unified media uploads invariant**: the mixed `uploads/` library must stay visible in
  `GET /api/media/unified` typed (`image`/`video`/`audio`) listings, not only `type=all`:
  merge `storage.list_user_media(user_id, "uploads")` into typed views, classifying each
  object via stored `media_type` → `content_type` → extension (skip non-media uploads) and
  merging only uploads whose kind matches the typed view, plural `type=images`/`videos`/`audio`
  aliases included; `StorageClient.list` fills `content_type` from the same per-object HEAD
  that supplies `modified_at`, so the content-type branch works for extension-less uploads.
  Uploads keep `url: /user/media/uploads/<filename>` so picker fetch paths work unchanged.
  `MyMediaTool` selection-mode pickers must pin `filter` to their prop (a saved gallery
  filter must not override), pass `audio` through to `listUnifiedMedia`, and upload new
  picker files to the typed `images`/`videos`/`audio` prefix so they appear under the
  active filter. Keep the picker's extension allowlist in step with the backend classifier
  (a file with an empty browser MIME falls back to its extension);
  `test_picker_extension_allowlist_matches_backend_classifier` pins the two lists equal.
  Multi-select picker keys
  are `item.url || item.filename` so same-named `uploads/` and typed rows stay distinct;
  post-upload matching compares the stored `<prefix>/<filename>` path so admin
  `/admin/user-media/<uid>/...` rows match the owner URL the upload response returns, and
  requires the uploader's own item (`owner_id` or the admin URL uid) so another user's
  same-named file is never selected. Uploads stay disabled while the admin filters hide
  the uploader's own user rows (User ID pointing at another user, Source, Visibility);
  the file always lands in the uploader's own library. `svg` stays out of both allowlists:
  `/user/media` serves it inline without `nosniff`.
  Evidence: issue #401, PR #405, 2026-12-30.
  - **Changelog fragment newline**: every new `changelog/*.md` fragment must end with a trailing
    newline; the pre-commit `end-of-file-fixer` hook rewrites the file and fails CI otherwise.
    Check `tail -c1 file | od -c` before pushing. Evidence: PR #416 and PR #431 pre-commit
    failures, 2026-12-31.
  - **Audit needle cache**: `scripts/audit_legacy_references.py` memoizes the tuple-needle
    expansion used by `_matches()` on the effective `homes` from `_home_roots()`; key on
    `homes` (it also depends on `$HOME` and `_AUDITED_HOME`), never on `home_root`, so
    environment changes cannot reuse stale spellings. `_needle_patterns()` also `lru_cache`s the
    compiled boundary patterns per expanded spelling tuple from `_expand_needle()`, and
    `_matches()` skips the regex engine when a spelling is absent (`one not in text`): a
    60,000-line/5.1 MB scan went from 717,360 `re.search`/359,280 `re.escape` to 0/6 with
    12 `re.compile`, min 3.196 s → 0.614 s (plain needle; 2.914 s → 0.557 s for a symlink alias).
    Evidence: issues #334, #351, PRs #433, #471, 2026-12-31/2027-01-01.
  - **MyMedia single-select picker click targets**: every click target on a media card —
    the card body and the hover `.select-checkbox` overlay — must select through the
    picker callback (`onSelectItem`) when in single-select picker mode (`selectionMode` +
    `onSelectItem`, without `multiPick`); the checkbox must never fall back to the
    internal browsing `toggleSelection`, which marked the card visually and swallowed
    the click. Picker mode locks the media-type dropdown to the `filter` prop and
    restores the browsing filter when the picker closes. In Dashboard, the output panel
    must keep the I2V creations picker visible while `i2vCreationsMode` is active (an
    active `output` used to replace MyMediaTool), pass `filter="image"` while picking,
    and keep `onCreationsModeChange` a stable `useCallback` because ImageToVideoTool's
    effect re-runs on identity changes. `selectCreation` must check `response.ok` before
    using the fetched blob. Evidence: issue #487.
  - **Shared-inode reclaim attribution**: `report_model_usage.classify` exposes `nlink` and
    `shared_with` on hard-linked entries and gives `reclaimable == allocated` only to a
    lone-link unreferenced inode; shared links stay `reclaimable: 0` (deleting one frees
    nothing) while `bytes["none"]` counts the inode once. The human summary groups a reclaimable
    shared inode on one line listing every path with "freed only when all N links are removed"
    — never credit one path. Keep both group-exclusion guards (referenced sibling, link outside
    scanned roots) and the unlink-one-link regression tested. Evidence: issue #336, PR #432.
  - **RunPod 10 MiB request limit**: RunPod rejects `POST /run` bodies over 10 MiB
    (`exceeded max body size of 10MiB`); cloud adapters send base64 media in `extra_input`, so
    a large input image alone can trip it. `runpod_payload_limits.enforce_runpod_payload_limit`
    (called by `RunPodClient.submit_workflow` and `submit_workflow_sync`) downscales and
    JPEG-re-encodes `input.images` to fit (50 MP decode cap); `v2_api` maps genuine size failures to
    HTTP 413 and invalid/undecodable media to HTTP 400 with actionable details. Never add a RunPod
    submit path that bypasses the guard. Evidence: issue #436, 2026-12-31.
  - **Linked-tree bytes and aliases come from one walk**: `report_model_usage._scan_linked_tree`
    returns the unique behind-the-links regular-file bytes and the symlinked-weight
    `(basename, resolved_target)` aliases together; `_weight_inventory(..., aliases_out=...)` fills
    the alias set during its sizing pass, and `main`/default `classify` reuse both instead of
    calling `_linked_weight_aliases` again. Keep `seen_dirs`/`seen_files` shared across linked
    entries, recurse into nested directory symlinks, and keep the walk-count tests (main,
    classify, nested links, symlinked `--models-root`). Evidence: issue #340, PR #435.
  - **Audit runtime dir tests**: Python 3.12's `Path.iterdir()` does not route through
    `os.scandir`, so directory-discovery permission tests must monkeypatch `Path.iterdir`
    directly; `chmod 000` tests fail under root (CAP_DAC_OVERRIDE). Unreadable default unit dirs
    now yield NOT-audited/exit 6, never a silent skip. Evidence: issue #337, PR #434.
  - **Worker-registry checkpoint upgrade order**: When a worker-registry checkpoint is upgraded
    for a MiniMax-H3 model variant: roll out the HF mirror files and the RunPod worker image WITH
    the new registry entries BEFORE the backend switches the variant filenames in
    `comfyui_client.py`; keep the legacy registry entries so in-flight jobs and older backends
    still resolve the old files. Name backend variants by registry filename, not by version
    history; the catalog then only needs the new `used_by model_variant` line. Evidence: PR #438.
  - **RunPod deploy env-file resolution**: RunPod deploy scripts
    (`deploy/runpod-minimax-h3/deploy.sh` and `scripts/apply_runpod_endpoint_defaults.py`) must
    resolve their env file with backend precedence: `OELALA_ENV_FILE` when set (expanduser, so
    `~user` works; a missing override fails clearly), otherwise the checkout-root `.env`. Export
    the resolved `RUNPOD_API_KEY` and the resolved `OELALA_ENV_FILE` to the Step 6
    endpoint-defaults subprocess so one deploy run completes template update + endpoint defaults;
    tests must scrub ambient `RUNPOD_*` variables and guard passwd lookups. Evidence: issue #440,
    PR #443.
  - **Interpreter-dependent JSON recursion markers**: `_direct_url_path_values()` returns
    `"RecursionError"` when `json.loads()` trips its recursion guard first and
    `"nesting depth exceeded"` when the parser accepts the document and the iterative walk crosses
    `MAX_DIRECT_URL_DEPTH`; the deep `direct_url.json` recursion regression must accept both
    markers and add a deterministic test for the parser-accepted branch (monkeypatched
    `json.loads`) so it never depends on the CPython build. Evidence: issue #359, PR #444.
- **PR-Piet large-diff review fallback**: the default tier-1 PR-Piet run
  (`deepseek/deepseek-v4.1-flash-1214`, reasoning effort max, 131072 output cap) can fail repeatedly
  on a very large diff (PR #406, ~173k tokens: five failed runs,
  `EmptyTruncatedResponseError: finish_reason 'length' but no content received`, then
  `FallbackEligibleError: model response did not contain a non-empty review mapping`; no review
  posted). The reusable PR-Piet workflow's parser `scripts/parse_review_command.py` supports
  `/review=<model>` gated by `config/models.allowed.yaml`; posting exactly
  `/review=deepseek/deepseek-v4.1-flash` produced a completed review on the same head (`COMMENTED`
  23:04:09Z). A failed run is never a review; never edit workflows to bypass review; use the
  supported allowlisted model override when the default keeps failing on a large diff.
- **COMMENTED-review merge readiness**: a completed `COMMENTED` PR-Piet review on the current head
  with every finding handled (fix, or evidence-backed reply in the inline thread and resolved from
  `m0nk111`), 0 open threads and passing checks is merge-ready; an `APPROVED` review is not
  required. PR #406 merged on head `17d1168a` with a COMMENTED review (0 blocking, 1 non-blocking
  refuted with repo evidence and resolved), 0 open threads, 15 checks passing, and the 15-minute
  window anchored at the last finding answer / check completion (23:05:05Z → 23:20:05Z; merged
  23:20:32Z → `bc7821e`). A merge gate that accepts only `APPROVED` is stricter than the rules and
  aborts valid merges.

- **Pre-commit hook gate for new/changed files**: every new or changed file must end with a single
  trailing newline and pass the repo's real pre-commit hooks before pushing — `end-of-file-fixer`,
  `trailing-whitespace`, `ruff`/`ruff-format` (on `src/`) and `sync-agent-docs`. CI's required
  `Pre-commit checks` job runs those hooks and fails when they modify files, so run
  `pre-commit run --files <changed files>` (or `uvx --from pre-commit pre-commit run --files ...`)
  locally before the push. Evidence: PR #453 head `e98dd71` failed run 53057417236 (missing EOF
  newlines plus ruff-format), fixed at `ad8f7f5`; PR #451 changelog EOF failure 164295105925,
  fixed at `5fa95e7` (2026-12-31/2027-01-01).

- **Health tunables must resolve at call time**: env-derived tunables must not be bound into
  function default arguments or frozen constants. Resolve inside the call with
  parse/validate/clamp (`_bounded_positive_int_env`), fall back to the module constant for
  empty/non-int/non-positive values, keep an explicit override (`max_workers`), and pin
  call-time + env-change behaviour with a pre-fix-failing test. Evidence: issue #362, PR #461
  (`da3df2df`); `HEALTH_PROBE_MAX_WORKERS` was bound as a `_ProbeState.run()` default at import,
  so changing the env between calls had no effect.

- **V2 local-job webhook claims live for the job's resolvable lifetime**: local V2 jobs are
  tracked by `track_v2_local_job` and terminalized in `_resolve_local_job_result`;
  `ws_manager.register_job` is only called by the inpaint endpoint, so webhook emission cannot
  depend on `ws_manager`. At-most-once claims must be keyed by job and retained while the job's
  result remains resolvable — released when the local result cache entry is discarded or a
  cancelled job has no cached result, never count-evicted (10k other claims could evict a key and
  allow a duplicate terminal event). Cloud/RunPod jobs are tagged `source: "v2"` at submission
  (`_submit_to_runpod`) and `_emit_v2_terminal_webhook` (generalized from the local path) fires
  `job.completed`/`job.failed` once at every cloud terminal path (`_handle_cloud_job_status` +
  cloud poller expiry) through the same job-keyed `claim_job_event` guard; cloud `job.queued`
  fires once after a successful dispatch, failed submissions emit nothing and trigger failures
  stay non-fatal. Claims are process-local, so a cloud job restored from `cloud_jobs.json` and
  re-resolved after a restart can emit a terminal event again (documented durability gap).
  Evidence: issues #462, #466, PRs #463 (`12d2c3d`), #467.

- **Audit wrapper exemption is conservative by design**: an ancestor without `SELF_NAME`/
  `SELF_EXCLUDE` is exempt only when every audited-path occurrence is the value of the audit's
  own argparse path options (`--path`/`--units-dir`/`--cron-dir`/`--proc-root`/`--repos-root`/
  `--home`, separate or `--opt=value`) and every other token is a plain program/script token or
  audit flag. Any wrapper option, shell cluster/inline code, config flag, attached/plus option,
  unrecognized launcher, positional path or boundary-aware tree-naming token reports fail-safe.
  This replaced a many-round option-parser arms race; extend by defaulting to report, not by
  adding special cases. Evidence: issue #355, PR #458 (2027-01-01).

- **Execution-script alias audit**: `_execution_content_hits()` passes `script_semantics=True`
  to `scan_file()`; script lines are parsed with `_shell_embedded_paths()` and only concrete
  `/`, `~/`, `$HOME/...` path words are link-checked with `_link_hits()` (home shorthands
  resolved via `_home_roots`, unresolved reported NOT audited). Do not link-check helper `%...`
  specifier tokens in script bodies (`date +%Y/%m/%d`, `printf %s`), and do not use blanket
  incomplete coverage for scripts (clean scripts become exit-6 noise). Both Exec* and cron
  external scripts are covered through the shared `_execution_content_hits()`. Evidence:
  issue #338, PR #469.

- **`.egg-link` pointers**: a legacy `.egg-link` editable-install pointer is only caught when
  both `_is_pointer_filename()` and `_repo_pointer_paths()` know the suffix
  (`:(glob)**/*.egg-link`); only the first line is the project path value (relative values
  resolved against the file's own directory), later lines are package directories and stay
  literal-scan only. Evidence: issue #353, PR #470.

- **Repo pointer deep symlinks**: `_repo_pointer_paths()` inventories deep symlinks inside
  repository pointer directories with `:(glob)**/{name}/**` plus the pointer filenames,
  matching the tree-pass handling; reported pointer paths use line-0 semantics where a line
  does not exist. Evidence: issue #358, PR #468.

- **Webhook target SSRF checks**: use explicit address categories, not just `is_global`:
  Python `ipaddress.is_global` is `True` for multicast (`224.0.0.1`, `ff02::1`) and older-Python
  IPv6 site-local (`fec0::1`); reject `is_private`, `is_loopback`, `is_link_local`,
  `is_multicast`, `is_unspecified`, `is_reserved`, `not is_global`, IPv6 `is_site_local`, and
  classify `ipv4_mapped` recursively; also reject local hostnames. DNS resolution happens at
  delivery time (async `to_thread(socket.getaddrinfo)` with timeout); any non-public/invalid/
  no address or DNS error blocks delivery fail-closed; `webhook_deliveries.status` allows only
  `pending`/`success`/`failed`/`retrying`, so blocked deliveries record `failed`. httpx
  defaults `follow_redirects=False`; pin it explicitly. The residual DNS-rebinding window
  between check and connect is documented. Evidence: issue #472, PR #473.

- **API contract-parity tests**: FastAPI 0.168+ stores routers added via `include_router`
  lazily (`_IncludedRouter`) in `app.routes`, so scanning `app.routes` misses `/v2/*` and
  `/webhooks/*`; derive runtime paths from `app.openapi()['paths']`. Compare normalized
  Pydantic property schemas (drop `title`/`description`/`default`, map `#/$defs/` to
  `#/components/schemas/`) so type/nullability drift fails, not just property names/required.
  Note the truthful auth split: only `POST /v2/generate` requires JWT Bearer; `GET /v2/adapters`,
  `GET /v2/catalog` and `POST /v2/estimate` are public. Evidence: issue #474, PR #475.

- **Public V2 endpoint additions and the curated spec**: `sdk/openapi.json` is hand-maintained
  (not generated), and the contract tests only assert documented→runtime, so a new public V2
  operation needs the spec entry (X-Request-ID parameter/response headers, `V2Error`/
  `V2ValidationError` envelopes, transitive component schemas from `app.openapi()`), plus
  `docs/API_CONTRACT.md` and the `REQUIRED_OPERATIONS`/`V2_OPERATIONS`/`PUBLIC_OPERATIONS` test
  lists. Tests that build the full adapter registry with `create_registry()` must isolate
  `compute_backends._json_path` (missing file) and clear `COMPUTE_NODE_*`/`COMFYUI_WINDOWS_*`,
  otherwise the gitignored host inventory changes which adapters register. Evidence: issue #500
  (`GET /v2/catalog`).

- **Agent-facing surface parity**: `tests/test_contract_parity.py` scans API path literals from
  the Python/JS SDKs, CLI and MCP server (Python `ast` skipping docstrings; a JS/TS
  string/template scanner) and compares normalized templates to `app.openapi()["paths"]`.
  FastAPI's built-in `/openapi.json` is served in `app.routes` but absent from
  `app.openapi()["paths"]`, so it is the one commented allowlist entry. Public V2 operations in
  `sdk/openapi.json` must stay mentioned in `llms_api.LLMS_TXT` and `docs/API_CONTRACT.md`; use
  a commented omission only for intentional docs gaps. Evidence: issue #510.

- **V2 module identity for test patching**: the app imports the V2 router as
  `src.backend.generation.v2_api`, while tests often import `generation.v2_api`; these are
  distinct module objects with separate globals. App-level V2 tests must patch `_router`/
  `_registry` on `src.backend.generation.v2_api`, or the endpoints still see the uninitialized
  globals and return 503. Evidence: PR #481, issue #480.

- **Starlette unhandled-500 request-ID header**: Starlette 1.10 `ServerErrorMiddleware`
  (outermost; same in 1.11.2) runs the `Exception` handler outside the user middleware stack,
  so unhandled 500 responses bypass the `X-Request-ID` middleware. Set the header inside the
  handler itself; tests need `TestClient(..., raise_server_exceptions=False)` to inspect that
  response. Evidence: PR #481, issue #480.

- **Local ComfyUI core video nodes**: local ComfyUI 0.47 has no VideoHelperSuite, so local
  video workflows must use core `LoadVideo`/`GetVideoComponents`/`CreateVideo`/`SaveVideo`
  (with `UpscaleModelLoader`/`ImageUpscaleWithModel` for upscale). `SaveVideo` writes its mp4
  under the history `images` key, so output trackers (job resolver and progress-monitor
  auto-upload) must classify `images` entries by video extension; its V3 dynamic combo inputs
  use dotted API-prompt keys (`format`, `format.codec`, `format.codec.encoding`,
  `format.codec.encoding.crf`). Upscale model filenames in `UPSCALE_MODELS` must match the
  installed `models/upscale_models` files. Evidence: issue #486.

- **Local ComfyUI core SeedVR2 nodes**: ComfyUI 0.47 core ships `SeedVR2Preprocess`,
  `SeedVR2Conditioning`, `SeedVR2TemporalChunk`, `SeedVR2TemporalMerge` and
  `SeedVR2PostProcessing` (the official `blueprints/Upscale Video (SeedVR2 3B Int8).json` has
  the full chain), but core loading goes through `UNETLoader` (`models/diffusion_models` /
  `models/unet`) and `VAELoader` (`models/vae`). The host's SeedVR2 files live in
  `models/SEEDVR2/` (not scanned by any core loader) and the old
  `ComfyUI-SeedVR2_VideoUpscaler` custom pack is not installed, so the video-upscale
  `quality`/SeedVR2 preset was removed (issue #490). Re-add it only after the models are visible
  to the core loaders and the graph has been verified against live ComfyUI. Evidence: issue #490.

- **LoRA registry additions and the model catalog**: a new `docs/lora_registry.yaml` entry is
  YAML-only for the runtime (`/loras/registry` reads the registry directly; refresh with
  `POST /api/loras/refresh` or wait out the 300 s `lora_cache` TTL). The catalog also carries
  curated LoRA facts now: `scripts/build_model_catalog.py` matches installed LoRA entries to the
  registry by lora-root-relative path, then bare basename (the local scan flattens LoRA
  subdirectories), and writes a `curated` block (recommended strength/range, trigger
  words/mode/examples, usage notes) plus a "Curated LoRA settings" table in
  `docs/MODEL_CATALOG.md`. Regenerate the catalog when adding or changing registry entries for
  installed LoRAs; no CI workflow runs `--check`. Root-level `.safetensors` files in the private
  LoRA mirror (`m0nk111/oelala-loras`) have no target subdirectory: merge them by basename into
  the existing LoRA entry and skip unmatched files — never pass a slash-less key to
  `classify()`. Evidence: issues #485/#495, PR #489.

- **Gallery UUID path-param guard**: every gallery route taking `{media_id}` (`GET /{media_id}`,
  `/{media_id}/workflow`, `/{media_id}/file`, `POST /{media_id}/like`, `DELETE /{media_id}`)
  and `GET /api/gallery/users/{user_id}` validates the id through the shared `_validate_uuid`
  helper (`src/backend/gallery_api.py`) before any Supabase call: `validate_media_id` returns
  `404 {"detail": "Media not found"}`, `validate_user_id` returns `404 {"detail": "User not found"}`,
  and both canonicalize valid UUIDs. A dependency's parameter name must match the path parameter:
  `validate_media_id(media_id)` cannot guard `/users/{user_id}` because FastAPI would turn
  `media_id` into a required query param and pass the raw `user_id`. Without the guards,
  malformed paths reach PostgREST as uuid filters (e.g. `published_media.id = 'publish'` or
  `published_media.user_id = 'file'`) and log a 500 `22P02` traceback. FastAPI matches routes in
  definition order: `/users/{user_id}` is declared before `/{media_id}/file`, so
  `/api/gallery/users/file` hits the user endpoint, not `media_id="users"`; new `{media_id}` or
  `{user_id}` routes must reuse the matching guard. Evidence: issues #488, #497.

- **Subprocess stdio tests and JSON parser variance**: tests that spawn `sys.executable` must
  preserve the interpreter's runtime library variables (`LD_LIBRARY_PATH`, plus platform
  equivalents) instead of a stripped env; setup-python on the CI runners locates libpython only
  via `LD_LIBRARY_PATH`, so a stripped subprocess env exits 127 there while passing locally.
  `json.loads` also raises `RecursionError` for deeply nested input on Python 3.12 but parses it
  on 3.14: stdio framing regressions should assert the server survives and keeps serving rather
  than one version-specific error code. Evidence: issue #501, PR #502 (`tests/test_mcp_server.py`).

- **MCP protocol advertisement and JSON-RPC ids (PR #502, issue #501):** advertise only protocol
  revisions whose required JSON-RPC features are implemented — 2025-06-18 removed JSON-RPC
  batching, so do not advertise 2025-03-26 / 2024-11-05 unless batch dispatch is implemented (an
  advertised older revision that receives a batch array must otherwise answer `-32600`). Validate
  the JSON-RPC `id` before dispatch: string, number and null are allowed; boolean (an `int`
  subclass in Python), object, array and non-finite float (`NaN`/`Infinity`) must return `-32600`
  with `id: null`. Evidence: issue #501, PR #502 (`mcp-server/oelala_mcp/server.py`, tests in
  `tests/test_mcp_server.py`).

- **Media delete semantics (issue #511, PR #516):** PostgREST `eq.` filters must double-quote
  values containing reserved characters (`, . : * ( )`) and escape embedded `"`/`\`; storage
  paths always contain a dot, so quote them (`_postgrest_eq_filter` in
  `src/backend/media_service.py`). `StorageClient.delete` is idempotent for a missing key
  (`remove_object` succeeds → `True`; `False` means an S3Error), so `DELETE /user/media` reaches
  the `user_media` row cleanup on retry. In `/delete-comfyui-media`, once an existing candidate
  fails to delete, stop instead of falling through to the flat basename or local fallback — that
  could delete an unrelated same-named file.
- **MinIO region pin (issue #512):** both `Minio` clients in `src/backend/storage_client.py`
  (internal and public presign) must get a pinned region (`MINIO_REGION`, default `us-east-1`,
  or `StorageClient(region=...)`). Without it, every `presigned_*` call makes a synchronous HTTP
  `GetBucketLocation` request on the asyncio event loop, so a storage outage can freeze the
  backend; presign tests block `_url_open`.
- **T2I model registry and UI defaults (issue #517):** Krea 2 checkpoints are resolved by exact
  ComfyUI filename through `KREA2_MODELS` in
  `src/backend/generation/adapters/local/t2i_krea2.py` (Turbo = 8 steps / CFG 1.0 / euler/simple,
  Muse V4.5 = 10 steps / CFG 1.0 / euler/beta; unknown/empty input falls back to Turbo with a
  warning; the scheduler comes from the registry, not the request). The T2I tool's `MODEL_GROUPS`
  metadata must mirror those settings: switching models applies steps/cfg/guidance/sampler/
  scheduler defaults, Flux-family adapters read the request's `cfg` as guidance (send the
  guidance slider there, not the SDXL CFG state), and Krea 2 sends its registry
  sampler/scheduler because the UI exposes none. Evidence: issue #517.
- **Model catalog regeneration from a worktree (issue #517):** `scripts/build_model_catalog.py`
  reads the HF token only from `ENV_FILE = <repo>/.env` and resolves local ComfyUI via
  `LOCAL_COMFYUI_DIR`/systemd. A worktree has no `.env`, so load the worktree script via
  `importlib`, override `mod.ENV_FILE` to the main checkout's `.env` (never pass tokens in
  argv/logs), run with `LOCAL_COMFYUI_DIR` set to the ComfyUI root, and finish with `--check`.
  Quantization tokens are literal and lowercased: CivitAI's hyphenated `INT8-ConvRot` needs its
  own `int8-convrot` → `int8_convrot` token before the generic `int8` match.
- **I2I model registry invariant (issue #518):** the cloud Transform checkpoints offered in
  `ImageToImageTool.jsx` (`CLOUD_TRANSFORM_MODELS`) must mirror the RunPod I2I worker registry
  (`deploy/runpod-i2i/handler.py` `CLOUD_I2I_MODELS`): Pony Diffusion V6 XL (default) and
  Juggernaut XL Ragnarok. `collect_required_model_filenames` must inspect `ckpt_name` for
  `CheckpointLoaderSimple` workflows (alongside `unet_name`/`clip_name`/`vae_name`/`lora_name`)
  or referenced cloud checkpoints never download; rebuilding the worker image is an operator
  follow-up. AI Edit exposes only Qwen-Image-Edit 2511 (`default`); offer no variants absent
  from `EDIT_MODEL_VARIANTS` and the worker registry (the stale JIB Mix copy was not wired).

## Maintenance

- This **AGENTS.md** is the single source of truth. `CLAUDE.md` and `.goosehints` are **synced
  copies** (not symlinks — repo may be cloned on Windows). After changing here, run
  `scripts/sync-agent-docs.sh`. A pre-commit hook asserts they stay in sync.

## GitHub Actions runners (central `m0nklabs` pool)

This project uses the **central org-level self-hosted runners** of the
`m0nklabs` organisation, which run ON THIS SERVER. There are 4 runners
(`m0nklabs-runner-1` through `-4`) that serve all projects. **Never add a
separate runner per project.**

- Host: `ai-kvm2`
- Labels (automatic): `self-hosted`, `Linux`, `X64`
- All 4 runners are **GPU-capable** (label `gpu`; 2× NVIDIA RTX on the host).
- Source of truth & configuration: the **public** repo
  `m0nklabs/github-action-runners` (see README.md and AGENTS.md there).

### Using runners in workflows

- Regular job (no GPU):
  ```yaml
  runs-on: [self-hosted, Linux]
  ```
- GPU job:
  ```yaml
  runs-on: [self-hosted, Linux, gpu]
  ```

### GPU runs SERIALLY (one at a time)

All runners share the same GPUs. **Every** GPU job must wrap its heavy commands
with the central lock so that 2 jobs never compete for the same cards:

```yaml
- name: Train
  run: /home/flip/github-action-runners/bin/gpu-run.sh <command>
```

### Generic (reusable) workflows

Instead of copying, use the generic workflows from
`m0nklabs/github-action-runners`: `python-ci`, `frontend-ci`, `go-ci`,
`rust-ci`, `gpu-ci`, `codeql-detect`. Call only the workflows for the languages
this project actually contains.

```yaml
jobs:
  codeql:
    uses: m0nklabs/github-action-runners/.github/workflows/codeql-detect.yml@main
    secrets: inherit
```

### Rules

- **Do not add per-project runners** — always use the org pool.
- **No GPU work without `gpu-run.sh`** — otherwise 2 jobs compete for the same cards.
- **Never commit secrets** in workflows.
- **Workflow concurrency (#407):** every PR-triggered workflow needs a `concurrency` block with
  `group: ${{ github.workflow }}-${{ github.event_name }}-${{ github.ref }}-${{ github.event_name == 'pull_request' && 'pr' || github.run_id }}`
  and `cancel-in-progress: ${{ github.event_name == 'pull_request' }}`. GitHub cancels a previously
  pending run in the same concurrency group even when `cancel-in-progress` is false, so non-PR
  events (push main, schedule, workflow_dispatch, pull_request_review) get a per-run group and
  never cancel each other; PR pushes share the ref group and cancel the superseded run.
  `tests/test_workflow_concurrency.py` enforces this; GPU Integration Tests is exempt (GPU lock).
