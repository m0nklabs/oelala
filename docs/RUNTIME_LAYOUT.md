# Runtime layout

What the application needs at runtime, where it expects to find it today, and what the clean
production layout must look like. This document is the measurement behind [#281]; the config schema
is [#282], the move is [#283], the cutover is [#284].

Paths here are written as placeholders on purpose — the repo does not carry host paths (rule 6).
The concrete values live in the deployment config.

```
<CHECKOUT>    the git checkout the backend runs from
<RUNTIME>     host location for runtime data that is not application code
<CENTER>      an empty directory the operator picks for the new home; the installer
              creates one subdirectory per concern inside it (comfy, data, minio, supabase)
<VENV>        the Python interpreter directory of the service (today the shared GPU venv)
<VENVS>       the directory on the host that holds virtualenvs
<ROOT>        the operator's home directory, used for paths outside the layout
```

## Why this exists

On 2026-11-28 production was found running a commit from 2026-10-03 **plus 46 modified and 23
untracked files whose contents exist in no commit anywhere**. Nobody could tell what was deployed,
because the checkout doubles as the working tree, the ComfyUI home, the media store and the log
directory. `git status` could not be read as a deployment signal, so it stopped being read at all.

That is a layout problem, not an accident: an application whose data lives inside its own source
tree cannot be cloned faithfully, rolled back cleanly, or audited.

## The path seam, as it is today

`src/backend/project_paths.py` is the intended seam. Every helper resolves **inside the checkout**
and nothing is configurable — there is not a single `os.getenv` in that module except
`ADMIN_DISK_ROOTS`:

| helper | resolves to | configurable |
|---|---|---|
| `checkout_root()` | `<CHECKOUT>` | no |
| `data_dir()` | `<CHECKOUT>/data` | no |
| `logs_dir()` | `<CHECKOUT>/logs` | no |
| `workflows_dir()` | `<CHECKOUT>/workflows` | no |
| `frontend_dir()` | `<CHECKOUT>/src/frontend` | no |
| `comfyui_dir()` | `<CHECKOUT>/ComfyUI` | no |
| `comfyui_output_dir()` | `<CHECKOUT>/ComfyUI/output` | no |
| `comfyui_loras_dir()` | `<CHECKOUT>/ComfyUI/models/loras` | no |
| `media_generated_dir()` | `<CHECKOUT>/media/generated` | no |

So the seam exists and is used — but it can only ever point back into the code. Moving data out is
therefore not a matter of "call the helper", it is a change to the helper.

## Literals that bypass the seam

`grep -rnE '["'"'"']/(home|mnt|srv|opt|data|var|usr/local)' src/backend --include='*.py'`

| file:line | literal | note |
|---|---|---|
| `src/backend/app.py:2204` | hardcoded SSD LoRA root | LoRA discovery, second candidate |
| `src/backend/app.py:3330` | hardcoded SSD LoRA root | module-level `LORA_DIR` |
| `src/backend/lora_scanner.py:39` | hardcoded SSD LoRA root | scanner's first entry |
| `src/backend/generation/lora_utils.py:33` | `os.getenv("LORA_SSD_DIR", <literal>)` | **the only one with an override** |
| `src/backend/app.py:717` | `/tmp` upload directory | writes user uploads to volatile storage |
| `src/backend/app.py:718` | `/tmp` generated directory | writes generated media to volatile storage |
| `src/storage/models.py:175` | `media_root: str = "<CHECKOUT>/media"` | a *default argument value* in the storage models, outside `src/backend` — the fifth literal, and the one a `src/backend`-only grep misses |

Two independent problems:

1. **The LoRA root** is four literals in three modules, only one of which reads its env var. That is
   [#256]'s scope and the `tests/test_no_hardcoded_host_paths.py` ratchet already freezes it at
   exactly these four.
2. **The upload/generated directories point at `/tmp`.** That is volatile: a reboot, a
   `systemd-tmpfiles` sweep or a packaged cleanup removes user uploads and freshly generated media
   without a trace. The ratchet does not catch it because its pattern covers
   `home|mnt|srv|opt|data|var|usr/local` — **`/tmp` is not in the list**. `project_paths` already
   offers `data_dir()` and `media_generated_dir()`, which these two call sites simply do not use.

## Runtime directories the code touches

Reference counts in `src/backend` (Python only), as a proxy for how entangled the layout is:

```
generated/        31 references
ComfyUI/output     5
ComfyUI/models     4
data/              3
uploads/           3
logs/              2
workflows/         2
```

The same sweep over `scripts/` finds **29** literals in 18 files. They are scripts rather than
service code, so they do not break production, but they carry the same "read the source to learn
where things live" cost and get the same treatment in [#283]:

| file | n | what it points at |
|---|---|---|
| `scripts/misc/rename_qwen.py` | 6 | `<CHECKOUT>/ComfyUI/models/…` and workflow JSON paths |
| `scripts/generate_sfw_batch.py` | 4 | `<CHECKOUT>/generated`, `ComfyUI/{output,input}`, a workflow JSON |
| `scripts/upload_with_dates.py` | 2 | `<ROOT>/legacy-backups/` |
| `scripts/minio-backup-mirror.sh` | 2 | `<CHECKOUT>/logs/minio-mirror.log`, `/usr/local/bin/mc` |
| `scripts/check_db_state.py` | 2 | `<CHECKOUT>` and `<CHECKOUT>/.env` |
| `scripts/migrate_gallery_likes.py` | 1 | `<CHECKOUT>/.env` |
| `scripts/upload_loras_to_hf.py` | 1 | the SSD LoRA root (same family as #256) |
| `scripts/mirror_civitai_model.py` | 1 | an SSD checkpoint root |
| `scripts/start_web.sh`, `generate-gource.sh` | 2 | `<CHECKOUT>` |
| `scripts/analyze_ui_logs.py`, `comfy_monitor.py`, `comfy_run.py` | 3 | `<CHECKOUT>/logs`, output prefixes |
| `scripts/test_sfw_generation.py`, `test_multigpu_wan.py`, `build_*`, `sync_loras_hf.py` | 5 | `<CHECKOUT>/…` and model roots |

Each is a one-off helper that assumed the checkout layout; none is reachable from the service.

### Per-directory verdicts

| directory | who writes it | configurable | when it is missing |
|---|---|---|---|
| `data/` | `app.py` — `cloud_jobs.json`, `generation_stats.json` via `paths.data_dir()` | helper exists, override in [#282] | **no mkdir at startup**; the state write fails |
| `logs/` | `app.py` — `logs/cloud/` via `paths.logs_dir()`, plus a per-run log dir | helper exists, override in [#282] | created on demand (`mkdir(parents=True, exist_ok=True)`) |
| `upload/` (uploads) | `app.py:717` — hardcoded `/tmp` | **no** — bypasses `project_paths` entirely | created (`mkdir(exist_ok=True)`) but on volatile storage |
| `generated/` | `app.py:718` — hardcoded `/tmp`; the MinIO path is separate | **no** — same bypass | created, again on volatile storage |
| `ComfyUI/output` | ComfyUI itself; the backend reads it via `paths.comfyui_output_dir()` | helper exists, override in [#282] | ComfyUI creates it |
| `ComfyUI/models` | nobody at runtime — read-only model lookups via `paths.comfyui_loras_dir()` | helper exists, override in [#282] | workflows fail to load the model |
| `workflows/` | read-only at runtime, but from **two** places: `workflow_loader.WORKFLOW_DIR` (repo-relative) and `comfyui_client.py`, which honours `OELALA_WORKFLOWS_DIR` | **partly** — the ComfyUI client is configurable, the loader is not | the loader's import-time default, or the override's value |
| `scratch/` | **no code reference at all** (every grep hit is prose) | not applicable | nothing — it is human/debug scratch, i.e. debris for [#288] |
| `media/` | broken symlink, so nothing resolves | helper exists but points at the dead link | documents/media URLs 404 |

### The wider sweep

The ticket asks for all of `src/`, not just `src/backend/*.py`. Measured with
`git grep` over tracked files:

| scope | host-path literals |
|---|---|
| `src/backend/*.py` | 4 (`app.py` ×2, `generation/lora_utils.py`, `lora_scanner.py`) |
| `src/storage/models.py` | 1 |
| the rest of `src/` | 0 |
| outside `src/` | committed **ComfyUI workflow exports**: `ComfyUI/user/default/workflows/*.json` carry absolute host paths (58 in one file alone), plus one changelog fragment |

The total across `src/` is therefore 5, not 4 — four in `src/backend` and one in `src/storage` — and the
largest concentration is not Python code at all:
workflow exports saved straight from a running ComfyUI. Those are data, not source, but they are
committed and they name a machine.

## Symlinks

Measured 2026-11-28 in the production checkout. Targets are placeholders — host values live in the
deployment config, not in this repository:

| symlink | target | verdict |
|---|---|---|
| `media` | `<RUNTIME>` outside the checkout | **broken**: the target no longer exists, so `media/generated` resolves to nothing — debris, not configuration |
| `external/HunyuanVideo/.venv` | the shared GPU venv | functional while that tool is used |
| `external/wan2.2/.venv` | `<VENVS>/_archive/<date>/…` | **broken**: the archived virtualenv it points at is gone |
| `ComfyUI/input/*` (15+) | back into `ComfyUI/custom_nodes/…/civitai/` | functional but circular — inside the runtime, moved as a unit with ComfyUI |

Both broken links are resolved by deleting them rather than by recreating the paths they expect
([#288]); recreating a path to satisfy a symlink would resurrect exactly the debris this epic removes.

## Environment variables

Measured 2026-11-28, and the numbers reconcile as follows — read this before trusting the table:

```
66   keys read through a literal os.getenv("KEY") call      135 call sites
 1   key read through a module constant   (ADMIN_DISK_ROOTS, see below)
 3   Guardian model keys read through ai_settings._env_model(name)
     (GUARDIAN_MODEL also has one literal read; H3_PROMPT_MODEL and VISION_MODEL are dynamic only)
 5   calls whose key comes from a variable (RunPod endpoint vars in runpod_defaults.py)
 n   the COMPUTE_NODE_{index}_* schema — open-ended by design (compute_backends.py builds the
     name from a counter), so it cannot be enumerated and is documented as a schema, not rows
```

Literal `os.getenv("KEY")` reads appear 135 times over 66 keys; the table also includes the two
Guardian model keys read through `ai_settings._env_model(name)` and one module-constant key
(`ADMIN_DISK_ROOTS`, below), for 69 named keys plus the open-ended schema. `GUARDIAN_BASE` is a
fallback read paired with `GUARDIAN_BASE_URL`:

> Guardian-only cleanup: the deprecated `/ollama/status` alias and the `OLLAMA_BASE` /
> `OLLAMA_MODEL` fallback reads have been removed (no deployment set them). `GUARDIAN_BASE_URL`,
> `GUARDIAN_BASE`, `GUARDIAN_API_KEY`, `GUARDIAN_MODEL`, `H3_PROMPT_MODEL` and `VISION_MODEL`
> are the remaining Guardian-related variables; H3 Prompt Writer model ids are
> configuration-driven (no committed default), see `docs/PROMPT_WRITER_PROVENANCE.md`.

| variable | sites | default in code |
|---|---|---|
| `AUTH_ALLOW_UNVERIFIED_JWT` | 1 | "1" |
| `BACKEND_PUBLIC_URL` | 1 | "https://api.oelala.xyz" |
| `CIVITAI_API_TOKEN` | 1 | — |
| `CLOUD_JOB_MAX_AGE` | 1 | "7200" |
| `CLOUD_POLL_INTERVAL` | 1 | "10" |
| `CLOUD_REFUND_RECONCILE_BATCH` | 1 | "25" |
| `CLOUD_REFUND_RETRY_BASE_SECONDS` | 1 | "30" |
| `CLOUD_REFUND_RETRY_MAX_SECONDS` | 1 | "3600" |
| `COMFYUI_BASE_URL` | 4 | "http://localhost:8188" |
| `COMPUTE_BACKENDS_JSON` | 1 | `str(_BACKENDS_FILE)` — `compute_backends.json` beside the module |
| `CREDITS_ENABLED` | 1 | "1" |
| `DEBUG` | 4 | "" / "0" |
| `EMAIL_FROM` | 1 | "Oelala <noreply@oelala.xyz>" |
| `FACE_LORA_BASE_MODEL` | 2 | "stabilityai/stable-diffusion-xl-base-1.0" / DEFAULT_BASE_MODEL_REF |
| `FFMPEG_BINARY` | 2 | — |
| `FFMPEG_PATH` | 2 | — |
| `FRONTEND_URL` | 1 | "http://localhost:5174" |
| `GUARDIAN_API_KEY` | 3 | "" |
| `GUARDIAN_BASE` | 4 | fallback source for `GUARDIAN_BASE_URL` / the Guardian client base |
| `GUARDIAN_BASE_URL` | 4 | required, no default; falls back to `GUARDIAN_BASE` |
| `GUARDIAN_MODEL` | 1 | "" |
| `H3_DEFAULT_PROMPT` | 1 | "" / DEFAULT_H3_DEFAULT_PROMPT |
| `H3_PROMPT_MODEL` | 1 | "" (ai_settings._env_model; no committed default) |
| `HF_LORA_TOKEN` | 2 | "" |
| `HF_TOKEN` | 2 | — |
| `HUGGINGFACE_TOKEN` | 2 | — |
| `LOCAL_COMPLETED_CACHE_TTL` | 1 | "600" |
| `LOCAL_JOB_POLL_INTERVAL` | 1 | "3" |
| `LORA_DIR` | 1 | `_CHECKOUT_ROOT / "ComfyUI" / "models" / "loras"` |
| `LORA_HF_FLAT_MIRROR_REPO` | 1 | "" |
| `LORA_HF_MIRROR_REPO` | 1 | "" |
| `LORA_HF_MIRROR_TOKEN` | 1 | falls back to `HF_LORA_TOKEN`, then `""` |
| `LORA_PUBLIC_EXCLUSIONS` | 1 | "" |
| `LORA_SOURCE_INDEX` | 1 | "" |
| `LORA_SSD_DIR` | 1 | deployment path (the SSD LoRA root) |
| `MINIO_ENDPOINT` | 1 | — |
| `OELALA_ADMIN_BYPASS` | 1 | "0" |
| `OELALA_DEBUG` | 15 | "0" |
| `OELALA_ENV_FILE` | 2 | — |
| `OELALA_WORKFLOWS_DIR` | 1 | `str(_CHECKOUT_ROOT / "workflows")` |
| `RESEND_API_KEY` | 1 | "" |
| `RUNPOD_API_KEY` | 2 | "" / "fallback-lora-key" |
| `RUNPOD_DEBUG` | 1 | "false" |
| `RUNPOD_ENDPOINT_ID` | 2 | "" |
| `RUNPOD_ENDPOINT_IDS` | 1 | "" |
| `RUNPOD_I2I_ENDPOINT_ID` | 3 | — |
| `RUNPOD_LTX23_ENDPOINT_ID` | 3 | — |
| `RUNPOD_MINIMAX_H3_ENDPOINT_ID` | 3 | — |
| `RUNPOD_QUEUE_TIMEOUT_SECONDS` | 1 | "300" |
| `SENTRY_DSN` | 1 | "" |
| `SENTRY_ENVIRONMENT` | 2 | "production" / 'production' |
| `SENTRY_PROFILES_SAMPLE_RATE` | 1 | "0.1" |
| `SENTRY_TRACES_SAMPLE_RATE` | 1 | "0.2" |
| `SITE_URL` | 2 | "http://localhost:5174" / "https://oelala.xyz" |
| `SMTP_HOST` | 1 | "" |
| `SMTP_PASS` | 1 | "" |
| `SMTP_PORT` | 1 | "587" |
| `SMTP_USER` | 1 | "" |
| `STORAGE_URL` | 1 | "http://localhost:9000" |
| `STRIPE_SECRET_KEY` | 3 | "" |
| `STRIPE_WEBHOOK_SECRET` | 2 | "" |
| `SUPABASE_ANON_KEY` | 2 | "" |
| `SUPABASE_JWT_SECRET` | 1 | "" |
| `SUPABASE_SERVICE_KEY` | 10 | "" / — |
| `SUPABASE_URL` | 12 | a literal Supabase project URL is hardcoded as the fallback (`admin_api.py`); the deployment's own URL belongs in its environment |
| `VISION_MODEL` | 1 | "" (ai_settings._env_model; no committed default) |
| `WEBHOOK_DEBUG` | 1 | "false" |
| `YT_DLP_PATH` | 1 | — |

`ADMIN_DISK_ROOTS` is missing from the table above and is listed here instead: it is read
through a module constant (`os.getenv(DISK_ROOTS_ENV)`), so a scan for literal `os.getenv("KEY")`
calls — which is how the table was generated — cannot see it. Any future reader regenerating this
inventory must grep for the *pattern* and for module-level key constants, not just literals.

| variable | sites | default in code |
|---|---|---|
| `ADMIN_DISK_ROOTS` | 1 (`project_paths.py`) | empty — comma-separated `name=path` pairs for the admin disk panel |

The five variable-key reads are all in `runpod_defaults.py`: a per-model defaults table
(`RUNPOD_ENDPOINT_DEFAULTS`) whose entries name their own variables —
`RUNPOD_LTX23_ENDPOINT_ID`, `RUNPOD_MINIMAX_H3_ENDPOINT_ID` and the generic
`RUNPOD_ENDPOINT_ID` fallback — read through `self.endpoint_env_vars` / `self.template_env_var`.
They are documented there rather than in the table because their names live in data, not in a call.

Three observations the inventory makes obvious:

- only a handful carry a documented default in `.env.example`; the rest are discovered by grep;
- several pairs mean the same thing and should be reconciled in [#282]
  (`HF_TOKEN` / `HUGGINGFACE_TOKEN` / `HF_LORA_TOKEN`, `DEBUG` / `OELALA_DEBUG`);
- almost no key is *required*: an unset value silently falls back, which is how a misconfigured
  deployment starts successfully and fails on first use. `GUARDIAN_BASE_URL` is the exception —
  unset, it returns an actionable configuration error rather than a localhost default.

## Service wiring

The four units as they exist today. `WorkingDirectory` is the directive that ties the deployment
to a directory, and it is the one [#284] has to repoint; `EnvironmentFile` carries the config.

| unit | WorkingDirectory | EnvironmentFile | ExecStart |
|---|---|---|---|
| `oelala-backend` | `<CHECKOUT>/src/backend` | `<CHECKOUT>/.env` | `<VENV>/bin/uvicorn app:app --host 0.0.0.0 --port 7998 --workers 1` |
| `oelala-frontend` | `<CHECKOUT>/src/frontend` | — (inherits the unit environment) | `/usr/bin/npm run preview -- --host 0.0.0.0 --port 5174 --strictPort` |
| `comfyui` | `<CHECKOUT>/ComfyUI` | — | `<VENV>/bin/python main.py --listen 0.0.0.0 --port 8188 --enable-manager` |
| `minio` | `/usr/local` | `-/etc/default/minio` (the `-` makes it optional) | `/usr/local/bin/minio server $MINIO_OPTS $MINIO_VOLUMES` |

Three of the four therefore point *into* the checkout through `WorkingDirectory`, and the backend
additionally loads its `.env` from there. That is the complete list a cutover has to rewrite.

The RunPod deploy scripts (`deploy/runpod-minimax-h3/deploy.sh` and
`scripts/apply_runpod_endpoint_defaults.py`) resolve the env file the same way as the backend:
`OELALA_ENV_FILE` when set, otherwise the checkout's `.env`. A deployment whose unit points at a
sibling env file therefore runs them with the same `OELALA_ENV_FILE` export.

## Target layout

```
<CENTER>/oelala-prd/        application code — a fresh clone, nothing else
<CENTER>/oelala-comfy/      ComfyUI: custom_nodes, workflows, input/output
<CENTER>/oelala-data/       media, generated, uploads, runtime JSON, logs
<CENTER>/oelala-minio/      object-store backing directory
<CENTER>/oelala-supabase/   migrations and project config (the project itself is hosted)
```

`<CHECKOUT>` becomes `<CENTER>/oelala-prd`, and every helper in `project_paths.py` gains an
environment override whose default is the current behaviour — so an unconfigured checkout keeps
working while a configured one points outside the source tree. The shared GPU virtualenv stays where
it is (immutable, shared by three units); it is runtime, not part of the layout.

## Rules for the migration

1. No symlinks between the concerns. If something needs a path, it gets it from configuration.
2. Model weights never live inside the code checkout.
3. Config is rebuilt from what the code reads, key by key — never copied from the current `.env`.
4. Data moves only with a verified backup; media is tens of gigabytes.
5. The old tree keeps serving until an explicit cutover.

## How to verify

```bash
# the ratchet: no host paths in the backend or the committed template.
# NOTE: its pattern covers home|mnt|srv|opt|data|var|usr/local — /tmp is NOT caught,
# which is why the /tmp literals below survive it. Closing that gap is [#283].
pytest tests/test_no_hardcoded_host_paths.py

# /tmp runtime directories, which the ratchet cannot see
# the trailing component is optional: a bare "/tmp" must match too
grep -rnE '["'"'"']/tmp(/[A-Za-z0-9_.-]+)?' src/backend --include='*.py'

# what the seam resolves to (run from src/backend, or set PYTHONPATH)
(cd src/backend && python -c "import project_paths as p; print(p.data_dir(), p.comfyui_dir())")
```

## Follow-ups

| item | issue |
|---|---|
| env overrides for every helper, documented schema | [#282] |
| move ComfyUI / data / minio out, empty the ratchet allowlist | [#283] |
| clean clone and service cutover | [#284] |
| salvage-or-drop the October batch first | [#285] |

[#256]: https://github.com/m0nklabs/oelala/pull/256
[#281]: https://github.com/m0nklabs/oelala/issues/281
[#282]: https://github.com/m0nklabs/oelala/issues/282
[#283]: https://github.com/m0nklabs/oelala/issues/283
[#284]: https://github.com/m0nklabs/oelala/issues/284
[#285]: https://github.com/m0nklabs/oelala/issues/285
[#288]: https://github.com/m0nklabs/oelala/issues/288
