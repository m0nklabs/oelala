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
  (torch 2.14.0+cu130, transformers 5.17). The backend also needs fastapi/uvicorn/web deps — see docs/HANDOFF.md 2026-10-19.
- **Frontend** — React 18 + Vite 7, **JSX only** (67 `.jsx`, 0 `.tsx`) in `src/frontend/src/`
  (port 5174). Supabase, Sentry, Recharts. Always use `apiFetch()` from `utils/api.ts`, never raw `fetch()`.
- **Execution / compute** — modular *compute backends*, each a configurable source that can run
  certain model families. The backend inventory (see `src/backend/generation/compute_backends.py` +
  `compute_backends.json`, editable via the Admin panel → "Compute") is the **source of truth**;
  the `COMPUTE_NODE_*` env schema in `.env` is only the fresh-install fallback. Backend types are an
  extensible enum: `comfyui` (any hosted/desktop ComfyUI reachable by `base_url`) and `runpod`
  (serverless container submitted via the RunPod client):
  - **ai-kvm2 local ComfyUI** — `localhost:8188` (default client, workflows in `workflows/`,
    models in `ComfyUI/models/`), DisTorch2 multi-GPU alloc `cuda:0,8gb;cuda:1,4gb;cpu,*` with
    **RTX 5060 Ti first** (cuda:0 = 5060 Ti 16GB = comfy default device; cuda:1 = 3060; pinned
    by UUID in `deploy/comfyui.service`). Managed by systemd `comfyui`; **`always_on`** (monifuse must not idle-stop it).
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
11. **GPU venv — PRODUCTION-CRITICAL**: `/home/flip/venvs/gpu` (symlink to `torch-sm120`, ±7.4 GB)
    is a shared runtime: `oelala-backend`, `oelala-frontend` (uvicorn deps) and `comfyui` all
    ExecStart from it. Deleting it takes ALL three services down (203/EXEC crash-loop).
    NEVER delete, move or recreate it outside an explicit operator-approved rebuild task;
    `/home/flip/venvs` is `chattr +i` protected. Don't create heavy project `.venv`s.
12. **Scope**: smallest correct change; follow existing patterns; don't reformat unrelated files.
13. **Loop device / debug code**: add debug logging with emoji prefixes (🐛🔍⚠️❌✅) and timestamps
    on every log line.

## Skills

When touching an area, read its detail-skill:
- Changelog fragments → `@docs/skills/changelog.md`
- ComfyUI workflows / generation modes → `@docs/skills/comfyui-generation.md`

## Available agents

- No repo-local Copilot agents — removed by design (see `.github/COPILOT_WORKFLOW.md` for the
  issue/PR automation flow and `.github/instructions/*.instructions.md` for domain scoping).

## References

- Detailed operational rules: `@.github/copilot-instructions.md` (Copilot-native, source of the
  critical rules above; also covers MinIO, Cloudflare/CORS, RunPod endpoints, DisTorch2).
- Architecture: `docs/ARCHITECTURE.md`; model inventory: `docs/COMFYUI_INVENTORY.md`.
- Model catalog: `docs/model_catalog.yaml` (generated `docs/MODEL_CATALOG.md`) — every component
  ComfyUI can load plus where it lives (local, Windows-PC, RunPod worker, HF mirrors, Civitai);
  regenerate with `scripts/build_model_catalog.py`, verify drift with `--check`.
- H3 prompt scene roll: `src/backend/generation/prompt_scene.py` + `h3_scene_vocab.json`
  (vocabulary and stage/foley guards; re-extract with `scripts/extract_h3_scene_vocab.py`).
- Compute backends inventory: `src/backend/generation/compute_backends.py` + `compute_backends.json`; admin UI under the Admin panel → "Compute".
- Todo list: `docs/TODO_LIST.md`.

## Maintenance

- This **AGENTS.md** is the single source of truth. `CLAUDE.md` and `.goosehints` are **synced
  copies** (not symlinks — repo may be cloned on Windows). After changing here, run
  `scripts/sync-agent-docs.sh`. A pre-commit hook asserts they stay in sync.

## GitHub Actions runners (centrale pool van `m0nklabs`)

Dit project gebruikt de **centrale org-level self-hosted runners** van de
`m0nklabs`-organisatie, die OP DEZE SERVER draaien. Er zijn 4 runners
(`m0nklabs-runner-1` t/m `-4`) die voor álle projecten werken. **Voeg nooit een
aparte runner per project toe.**

- Host: `ai-kvm2`
- Labels (automatisch): `self-hosted`, `Linux`, `X64`
- Alle 4 runners zijn **GPU-capabel** (label `gpu`; 2× NVIDIA RTX op de host).
- Bron van waarheid & configuratie: de **publieke** repo
  `m0nklabs/github-action-runners` (zie README.md en AGENTS.md daar).

### Runners gebruiken in workflows

- Gewone job (geen GPU):
  ```yaml
  runs-on: [self-hosted, Linux]
  ```
- GPU-job:
  ```yaml
  runs-on: [self-hosted, Linux, gpu]
  ```

### GPU loopt SERIEEL (1 tegelijk)

Alle runners delen dezelfde GPU's. **Elke** GPU-job moet zijn zware commando's
wrappen met de centrale lock, zodat 2 jobs nooit op dezelfde kaarten concurreren:

```yaml
- name: Train
  run: /home/flip/github-action-runners/bin/gpu-run.sh <command>
```

### Generieke (reusable) workflows

Gebruik in plaats van kopiëren de generieke workflows uit
`m0nklabs/github-action-runners`: `python-ci`, `frontend-ci`, `go-ci`,
`rust-ci`, `gpu-ci`, `codeql-detect`. Roep alleen de workflows voor de talen die
dit project écht bevat.

```yaml
jobs:
  codeql:
    uses: m0nklabs/github-action-runners/.github/workflows/codeql-detect.yml@main
    secrets: inherit
```

### Regels

- **Geen runners per project toevoegen** — gebruik altijd de org-pool.
- **Geen GPU-werk zonder `gpu-run.sh`** — anders concurreren 2 jobs op dezelfde kaarten.
- **Geen secrets committen** in workflows.
