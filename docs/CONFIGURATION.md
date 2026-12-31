# Configuration reference

How the backend is configured, which keys exist, and what a deployment actually has to set. The
point of this document is that nobody has to read the source to answer "what do I put in `.env`?".

## How the environment file is found

`app.py:resolve_env_file()` decides, in this order:

1. **`OELALA_ENV_FILE`**, when set. A path that does not exist is a hard error — a typo in the
   override must not silently fall back to something else.
2. Otherwise **`<checkout>/.env`**, derived from the module's own location. A worktree or a second
   clone therefore reads *its own* configuration instead of inheriting another deployment's.
3. An absent implicit file is allowed: the process starts with the ambient environment.

Real environment variables win over the file (`load_dotenv` does not override). That matters for
systemd `Environment=` lines and for tests, which must be able to pin a value without editing a
deployment's `.env`.

The RunPod deploy scripts (`deploy/runpod-minimax-h3/deploy.sh` and
`scripts/apply_runpod_endpoint_defaults.py`) use the same precedence: `OELALA_ENV_FILE` when set
(a missing path exits with an error), otherwise `<checkout>/.env`. `deploy.sh` exports the resolved
`RUNPOD_API_KEY` and `OELALA_ENV_FILE` to the endpoint-defaults subprocess, so a shared or sibling
env file works in one run:

```bash
OELALA_ENV_FILE=/path/to/shared.env deploy/runpod-minimax-h3/deploy.sh --skip-build
```

## Runtime layout keys

Eleven optional keys decide where the backend reads and writes. **Unset, every path keeps its
historical default**, so an existing deployment works untouched.

Nine of them resolve inside the checkout. Two do not: `OELALA_UPLOAD_DIR` and
`OELALA_GENERATED_DIR` default to `/tmp`, because that is where the historical code wrote them —
volatile storage that a reboot or a tmpfiles sweep clears. That is a property to fix in a
deployment, not a neutral default.

Setting them is what makes a clone faithful and `git status` a deployment signal again.

| key | default | what it holds |
|---|---|---|
| `OELALA_DATA_DIR` | `<checkout>/data` | JSON state written at runtime: jobs, stats, settings |
| `OELALA_LOGS_DIR` | `<checkout>/logs` | runtime logs |
| `OELALA_MEDIA_DIR` | `<checkout>/media/generated` | generated media on local storage |
| `OELALA_WORKFLOWS_DIR` | `<checkout>/workflows` | ComfyUI workflow registry and templates |
| `OELALA_FRONTEND_DIR` | `<checkout>/src/frontend` | built frontend assets |
| `COMFYUI_DIR` | `<checkout>/ComfyUI` | local ComfyUI installation |
| `COMFYUI_OUTPUT_DIR` | `<COMFYUI_DIR>/output` | ComfyUI's output directory |
| `COMFYUI_LORAS_DIR` | `<COMFYUI_DIR>/models/loras` | LoRA models for local workflows |
| `OELALA_UPLOAD_DIR` | `/tmp/oelala_uploads` | user uploads — **volatile**, set this in a real deployment |
| `OELALA_GENERATED_DIR` | `/tmp/oelala_generated` | locally generated media — same caveat |
| `OELALA_TOOLKIT_DIR` | `<checkout>/external/ai-toolkit` | the training toolkit used by face-LoRA jobs (8.8 GB) |

Semantics, all covered by `tests/test_project_paths.py`:

- **Blank is unset.** `OELALA_DATA_DIR=` (or whitespace) is not an override; it does not become the
  working directory.
- **`~` is expanded**, so a home-relative root can be written literally.
- **Verified against the live deployment.** The compatibility guarantee below only holds if no
  existing deployment already defines one of the new names, so it was checked, not assumed:
  `grep` over the production `.env` and `systemctl cat` over the four units found **none** of
  `OELALA_DATA_DIR`, `OELALA_LOGS_DIR`, `OELALA_MEDIA_DIR`, `OELALA_WORKFLOWS_DIR`,
  `OELALA_FRONTEND_DIR`, `COMFYUI_DIR`, `COMFYUI_OUTPUT_DIR`, `COMFYUI_LORAS_DIR`,
  `OELALA_UPLOAD_DIR`, `OELALA_GENERATED_DIR`, `OELALA_TOOLKIT_DIR` (2026-11-28; the last three
  were added by this PR after that check — the production `.env` was re-read, still none).
  Re-run that check before adopting these keys anywhere else.
- **Children follow their parent.** Moving `COMFYUI_DIR` carries `COMFYUI_OUTPUT_DIR` and
  `COMFYUI_LORAS_DIR` with it, unless those carry an explicit override of their own.
- **Not every directory is created for you.** Measured against the code on 2026-11-28:

  | directory | created by the backend | when |
  |---|---|---|
  | `OELALA_UPLOAD_DIR` | yes (`mkdir(parents=True, exist_ok=True)`) | at import |
  | `OELALA_GENERATED_DIR` | yes (`mkdir(parents=True, exist_ok=True)`) | at import |
  | `OELALA_LOGS_DIR` (+ `logs/cloud`) | yes (`parents=True`) | at import; a per-run log dir on first use |
  | `OELALA_DATA_DIR` | yes, lazily | on the first state write |
  | `OELALA_MEDIA_DIR` | **no** | must exist before the first request |
  | `COMFYUI_DIR`, `COMFYUI_OUTPUT_DIR`, `COMFYUI_LORAS_DIR` | **no** | owned by ComfyUI, not by the backend |

  A permission problem therefore surfaces at import for the first three, at first use for the
  data directory, and as a failed request for the rest — not as one uniform startup error.

## A deployment that keeps data out of the checkout

`OELALA_ENV_FILE` is special: it is read from the **process environment** before any env file is
loaded, so writing it inside `.env` is inert — it would have to be parsed first to know which file
to parse. On a systemd deployment it belongs in the unit:

```ini
# in the unit, not in a file
[Service]
Environment=OELALA_ENV_FILE=/path/to/oelala.env

# then, inside /path/to/oelala.env (or the backend's own .env)
OELALA_DATA_DIR=/path/to/oelala-data
OELALA_LOGS_DIR=/path/to/oelala-logs
OELALA_MEDIA_DIR=/path/to/oelala-media/generated
COMFYUI_DIR=/path/to/oelala-comfy
MINIO_DATA_DIR=/path/to/oelala-minio
```

The checkout then contains code and nothing else. That is the target of the clean-production epic;
see `docs/RUNTIME_LAYOUT.md` for the measurement behind it and the migration rules.

## The rest of the keys

`.env.example` is the reference for everything else — 51 documented keys grouped by integration
(Supabase, MinIO, Stripe, RunPod endpoints, Guardian/LLM providers, yt-dlp). Two rules apply to all
of them:

1. **Secrets never enter the repository.** `.env.example` carries placeholders (`https://xxxxx.supabase.co`)
   and every real value lives in the deployment's own `.env`.
2. **No host paths in committed templates**, including examples: a real path in `.env.example` gets
   copied into somebody else's deployment. `tests/test_no_hardcoded_host_paths.py` enforces this.

## Still to be configured by hand

Recorded in `project_paths.py` because they are neither checkout-relative nor covered by the keys
above:

- **`YT_DLP_PATH`** — third-party binary inside a virtualenv.
- **`MINIO_DATA_DIR`** — the object-store backing directory, owned by the MinIO unit rather than the
  backend.
