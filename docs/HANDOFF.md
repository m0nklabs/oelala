# HANDOFF — Oelala

> Cold handoff: current state, what changed, what is verified, what comes next.
> Hot rules live in `AGENTS.md`; per-change detail lives in `changelog/`.

**Updated:** 2026-09-30 (UTC) · **Owner:** operator (flip) · **Branch:** `main`

---

## 1. Where the system stands

| Piece | State |
|---|---|
| Backend | `oelala-backend` (systemd, :7998) — healthy, restarted after the changes below |
| Frontend | `oelala-frontend` (systemd, vite preview :5174) — rebuilt and restarted |
| Local ComfyUI | `comfyui` (systemd, :8188), always-on, DisTorch2 multi-GPU |
| H3 cloud worker | RunPod endpoint `oelala-minimax-h3`, template `fpfo4gmnrw`, image `20260930-*`, gpuIds `AMPERE_48,AMPERE_80` |
| Other workers | `oelala-ltx23`, `oelala-i2i` — deployed with the same download-fallback loop |
| Model mirror (checkpoints) | **public** HF repo `bomehika/oelala-models` (Dasiwa + legacy Eros beta5, 97.9 GB); Eros Max v1.0 on upstream `TenStrip/10Eros-Max` |
| LoRA mirrors | private `m0nk111/oelala-loras`, flat public dump `Serenak/chilloutmix` |

Secrets stay in `.env` (never committed): `HF_LORA_TOKEN` (private mirrors),
`HF_PUBLIC_TOKEN` (public mirror uploads), `CIVITAI_TOKEN` (Civitai downloads),
`RUNPOD_API_KEY`. The RunPod **template** env carries `HF_TOKEN`, `CIVITAI_TOKEN`
and `COMFYUI_PATH` — the worker container does not read the repo `.env`.

## 2. What this session changed

**MiniMax-H3 model variants (cloud)**
- `MINIMAX_H3_VARIANTS` in `comfyui_client.py`: `official`, `eros` (v1.0 hybrid
  8-step Turbo int8 HQ), `eros_int8_turbo` (v1.0 ref2va Orthfix Turbo int8),
  `eros_int8` (v1.0 raw ref2va int8 non-turbo), `dasiwa_turbo`, `dasiwa`.
  Turbo variants run draft/standard as 4/8 euler steps with **no** turbo LoRA and no
  sigma-shift node; non-turbo variants keep the caller's step count with
  `res_multistep` (floored to 20 via `min_steps` for `eros_int8` and `dasiwa`).
  A variant never silently swaps checkpoints.
- `quality_mode` + `model_variant` flow: frontend selectors → `/v2/generate`
  (`GenerationRequest`) → cloud adapters → builder. The legacy V1 form mapper was
  **dropping both fields** (`_PASSTHROUGH_FIELDS`) — fixed.
- Worker registry (`deploy/runpod-minimax-h3/handler.py`) downloads checkpoints
  **on demand** from the workflow instead of every entry at startup, so an Eros job no
  longer pulls the 21 GB official DiT. Failures now return the worker log tail plus a
  per-model existence pre-check, and ComfyUI's validation detail is surfaced.

**Mirrors and tooling**
- `scripts/mirror_civitai_model.py` — mirrors a Civitai file to the public model repo
  (filename resolved from the Civitai API, safetensors header summarized first).
- `scripts/extract_h3_scene_vocab.py` → `src/backend/h3_scene_vocab.json` (46
  dimensions, 772 options, 7 stage foley profiles, 15 style packs, 10 formats).
- `scripts/build_model_catalog.py` → `docs/model_catalog.yaml` + `docs/MODEL_CATALOG.md`
  (249 components with role, family, quant, sources and where each file lives).

**Prompt generation**
- `DEFAULT_H3_PROMPT_SYSTEM` gained **sound and body guards**: wet/close-mic sound must
  never read as chewing/crunch/eating; bodies keep two arms, two legs, one head, five
  fingers, no melt or face smear; continuity across cuts; one camera move per shot and a
  locked reference camera for image inputs.
- `src/backend/generation/prompt_scene.py` + `randomize` / `scene_seed` / `duration` on
  `/generate-prompt`: rolls a concrete scene (place, light, wardrobe, act arc with
  per-shot camera) and hands it to the prompt model as a constraint block; the rolled
  scene comes back in the response. 🎲 toggle in the Prompt Generator UI.

  **Frontend**
  - H3 model + sampling selectors in Text-to-Video and Image-to-Video (cloud only).
- "Use in tool" works again: `/user/media/{type}/{filename}/workflow` was unreachable
  (the generic `{filename:path}` route was registered first and swallowed `/workflow`);
  a route shim now registers ahead of it. Metadata extraction also reads the VHS
    `prompt` tag, not just `comment`.

  **MiniMax-H3 reference inputs and multi-scene sequence**
  - Video/R2V now accepts shared references in all three types: up to 9 pictures, 3 videos and
    3 audio clips (12 files total); audio requires a visual reference, and video soundtracks
    count as `<Audio N>` before standalone audio. Local and cloud adapters send the full media
    lists, and the RunPod worker sniffs/saves each file and rewrites the `r2v_*` workflow
    placeholders. **The H3 worker image must be rebuilt** before enabling the new worker handler.
  - `POST /v2/h3/sequence` queues 2–8 scenes (`H3_SEQUENCE_MAX_SCENES`, min 2) with shared
    references and settings; each scene is 5–15s snapped to 24fps 17k+5 frames, dispatched
    sequentially through the normal H3 adapters, billed per scene, and stitched server-side with
    ffmpeg (concat demuxer, libx264/aac). `GET /v2/h3/sequence/{id}` returns scene progress and
    the stitched result. Sequence state lives in `h3_sequence_jobs.json` without media; active
    sequences fail on backend restart.
  - Added `imageio-ffmpeg==0.8.2` to `requirements-web.txt` for hosts without system ffmpeg
    (the production venv needs that install).
  - The Video/R2V tool gained a Single clip / Multi-scene sequence toggle, scene editor,
    per-scene duration/credit estimate, progress polling and stitched video playback.
  - Sequence continuity is optional (`continue_from_previous_frame`): the runner extracts the
    previous scene's final frame with ffmpeg and anchors it at frame 0 of the next scene through
    `MiniMaxH3AddGuide` in both R2V workflows, without consuming reference slots or credits.
    `GET /v2/h3/sequence/{id}` now returns a dynamic `eta` (available after the first completed
    scene, based on completed scene wall time and remaining frames) and the progress card displays
    it; scene durations use a range slider.
  - Sequence scenes accept per-scene LoRA overrides: `loras: null` inherits the sequence-level
    default, a list overrides it for that scene, and `[]` explicitly disables LoRAs there. The
    Video/R2V sequence editor shows an "Override for this scene" control that copies the global
    stack, and "Use default" resets the scene to inherit.
  - Sequence frame continuity is also per-scene: `continue_from_previous_frame: null` inherits
    the sequence-level default, `true`/`false` overrides it for that scene, and the first scene
    is always unguided (normalized to `null`). Scenes 2+ show a per-scene continuity checkbox
    with a "Use default" reset in the sequence editor.
  - A finished sequence supports single-scene regeneration:
    `POST /v2/h3/sequence/{id}/scenes/{idx}/regenerate` takes a new prompt plus the current
    references, regenerates only that scene (with its per-scene LoRAs/continuity settings) and
    re-stitches the sequence. The result card lets you edit a scene's prompt and regenerate it;
    the other scenes must be completed and the sequence must not be active.
  - Sequence scenes accept per-scene reference media overrides: `input_images`,
    `input_videos` and `input_audios` are `null` to inherit the shared list, or a list to
    override that kind for the scene (`[]` explicitly removes it). Effective references are
    normalized and validated per scene with the R2V limits; sequence state stays media-free, so
    regeneration takes the client's resupplied effective references. Sequences where every scene
    overrides its media need no shared visual reference, and the combined shared plus per-scene
    media payload is capped by `H3_REFERENCE_MAX_TOTAL_BYTES`. The sequence editor has a
    compact per-scene media row (icon add buttons, chips and override/reset) that defaults to
    "using shared references".

## 3. Verified numbers (A40, 768×1344, 124 frames, same prompt/seed)

| Run | Steps | Wall time | Sharpness (Laplacian var) | Audio RMS |
|---|---|---|---|---|
| official full | 20 (res_multistep) | 688.6 s | 107.2 | −8.7 dB |
| official standard | 8 + turbo LoRA | 326.6 s | 21.9 | −29.4 dB (near silent) |
| eros draft (fp8 turbo) | 4 (euler) | 204.9 s | 25.4 | −7.7 dB |
| eros standard (fp8 turbo) | 8 (euler) | 325.2 s | 29.9 | −6.8 dB |
| eros int8 (non-turbo) at 4/8 | 4 / 8 | 210 / 337 s | 8.6 / 11.4 | ≈ −52 dB |

Reading: the Eros turbo files beat the official turbo-LoRA route at equal or lower step
counts and keep usable audio; official full remains the sharpness ceiling at ~3.4× the
cost of draft. The int8 Eros file behaves as the non-turbo variant (undercooked at 4–8
steps) — a 20-step run is still unmeasured.

## 4. Test state

`pytest tests/ --ignore=tests/gpu --ignore=tests/manual` → **632 passed, 7 failed,
8 skipped**. The 7 failures are **pre-existing**: verified on a clean worktree of
`85c7e25` (same 7). They are 4× `test_v2_api` (fixture passes `get_current_user=None`),
2× `test_storage_client` presigned URLs (MinIO env) and 1× `test_api_v1` credits (env).
`ruff check` is clean on everything touched. New coverage this session:
`test_minimax_h3_turbo.py`, `test_runpod_h3_ondemand.py`, `test_model_catalog.py`,
`test_prompt_scene.py`, `test_lora_download_token.py` (made hermetic — other modules
import `app.py`, which loads `.env` and set the mirror variables).

## 5. Open questions and carry-overs

1. **Provenance of the randomizer page** (`~/scratch/h3_porn_scene_randomizer (62).html`)
   — the file carries no author, generator marker or links, so it cannot be determined from
   the artifact. Vocabulary phrases were extracted (factual, low risk); porting its *code*
   would need the source.
2. **Windows-PC column in the catalog is `unverified`** for all 249 entries. The backend
   points at `windows-pc-comfyui` (`http://192.168.1.245:8188`, enabled) but the box did not
   answer within 55 s — re-run `scripts/build_model_catalog.py` when it is awake.
3. **Cold-start cost** — each cold worker still downloads the core set (text encoder +
   VAEs ≈ 21.5 GB) per job variant; a network volume would remove it (costs storage).
4. **AGENTS.md maintenance** (other repo): `guardian docs/HANDOFF.md` and
   `docs/AGENT_JOURNAL.md` are over budget — offer a batched archive-first pass.

## 5b. Legacy cleanup (in progress)

`docs/LEGACY.md` holds the inventory: which families are retired, what was deleted, what
is parked and where a parked file can be fetched again. Wan 2.2 is retired — the product
surface (adapters, UI, workflows, RunPod endpoint) has been removed and 43.4 GB of local
runtime weights deleted. The family is not fully off disk: ~116 GB of Wan 2.2 GGUF/fp8
weights and the umt5 encoders still sit on the ComfyUI extra model path declared in
`ComfyUI/extra_model_paths.yaml` (two dangling `Wan2.2-I2V-A14B-*Q8_0.gguf` symlinks point
at the deleted local files), and the ~13 GB LoRA set stays parked for a
possible open-weight Wan 3. Local re-fetch sources are recorded there.

## 6. LLM options for the prompt generator — built

All four landed (see `changelog/20261001-prompt-llm-options.md`):

1. **Model choice for the H3 skill** — the pinned Huihui-Qwen3.5-9B is the default, but any
   model in the list can be selected for H3 targets (the backend already accepted `model`).
2. **Scene mode** — `scene_mode` on `/generate-prompt`: `random` (dice roll), `creative`
   (the model picks place/lighting/wardrobe/mood/style/format from shortlists first, then
   writes the shots; falls back to a dice roll when the picker answer is unusable) or off.
3. **Model comparison** — `POST /generate-prompt/compare` (max 3 models) submits one queued
   job per model and returns job ids; the Prompt Generator polls `/llm-job/{id}` and shows
   the prompts side by side. Queue-based on purpose: one H3 skill run can take minutes.
4. **Per-call controls** — `temperature` (default 1.2) and `llm_seed` are request fields,
   with a temperature slider plus reset in the UI; `scene_seed` re-rolls the same scene.

Not yet verified end-to-end:

- No live call has gone through the creative picker or the comparison endpoint. The queue
  path and the JSON parsing are unit-tested; watch the first real run (an unusable picker
  answer falls back to a dice roll by design, so a bad run is still a valid prompt).
- Provenance of the randomizer page is still open (vocabulary phrases were extracted;
  porting its *code* would need the source).
- Private mirror cleanup (`m0nk111/oelala-models`, 77 GB of the private quota) and the
  `unverified` Windows-PC column in the model catalog are still pending.

## 7. Key commands

```bash
# tests / lint
/home/flip/venvs/gpu/bin/python -m pytest tests/ -q --ignore=tests/gpu --ignore=tests/manual
/home/flip/venvs/gpu/bin/ruff check src/ scripts/ tests/

# worker deploy (image build + template update)
./deploy/runpod-minimax-h3/deploy.sh

# mirror a Civitai checkpoint (resolves the upstream filename itself)
/home/flip/venvs/gpu/bin/python scripts/mirror_civitai_model.py --version <id> --file-id <id>

# regenerate the model catalog / check drift
/home/flip/venvs/gpu/bin/python scripts/build_model_catalog.py [--check]

# re-extract the H3 scene vocabulary from the randomizer page
/home/flip/venvs/gpu/bin/python scripts/extract_h3_scene_vocab.py --source "<page.html>"

# services (systemd only)
sudo -n systemctl restart oelala-backend oelala-frontend
```

## 8. Dependency manifest: GPU stack vs web stack

`requirements.txt` is the **GPU/ML** stack only (torch, transformers, triton, opencv,
minio, …); it cannot install the FastAPI backend on its own. The web/API runtime lives in
**`requirements-web.txt`** (fastapi, uvicorn, python-dotenv, sentry-sdk, PyJWT, Pillow,
python-multipart, httpx, minio, websocket-client, pyyaml, requests, cachetools, supabase).

| Host | Install |
|---|---|
| Full backend (GPU, production) | `requirements.txt` **and** `requirements-web.txt` |
| CI / non-GPU box / import check | `requirements-web.txt` alone (no torch) |

Verified 2026-10-27 on Python 3.12 in a clean venv: `import app` succeeds with no torch
installed, and `pytest tests/test_app_security_helpers.py` → 40 passed. CI now installs
`requirements-web.txt` and runs `import app` as a hard step, so a missing pin fails the
job instead of being skipped.

Known gap, tracked separately: `app.py` still lazily imports a `supabase_utils` module
that does not exist in the tree.
