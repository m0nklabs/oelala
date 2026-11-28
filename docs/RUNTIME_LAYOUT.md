# Runtime layout

What the application needs at runtime, where it expects to find it today, and what the clean
production layout must look like. This document is the measurement behind [#281]; the config schema
is [#282], the move is [#283], the cutover is [#284].

Paths here are written as placeholders on purpose — the repo does not carry host paths (rule 6).
The concrete values live in the deployment config.

```
<CHECKOUT>    the git checkout the backend runs from
<RUNTIME>     host location for runtime data that is not application code
<CENTER>      the operator's production home: <CENTER>/oelala-prd plus one directory
              per external concern (comfy, data, minio, supabase)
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

`workflows/` staying in the repo is deliberate — they are versioned inputs, not runtime state.

## Service wiring

All four production units point into the checkout: the backend runs with its working directory in
`src/backend` and its environment file in the checkout root, the frontend unit builds and previews
from `src/frontend`, and ComfyUI's unit runs from `<CHECKOUT>/ComfyUI`. Deploying therefore means
"mutate the checkout and restart", with no boundary between code and runtime.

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
# no host paths in the backend (the ratchet, with its /tmp blind spot closed)
pytest tests/test_no_hardcoded_host_paths.py
grep -rnE '["'"'"']/tmp/[A-Za-z0-9_.-]+' src/backend --include='*.py'

# nothing resolves inside the checkout once data roots are configured
python -c "import project_paths as p; print(p.data_dir(), p.comfyui_dir())"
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
