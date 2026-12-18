# Installation and deployment runbook

How to stand up oelala from scratch, what each directory is for, and how to deploy or roll back
without guessing. Companion documents: [`CONFIGURATION.md`](CONFIGURATION.md) for the keys,
[`RUNTIME_LAYOUT.md`](RUNTIME_LAYOUT.md) for why the layout looks like this.

Paths are written as placeholders (`<CENTER>`, `<VENV>`) — the repo does not carry host paths.

## What the layout is

```
<CENTER>/
├── oelala-prd/        application code — a git clone, and nothing else
├── oelala-comfy/      ComfyUI: custom_nodes, workflows, input/output
├── oelala-data/       media, generated, uploads, runtime JSON, logs
├── oelala-minio/      object-store backing directory
├── oelala-supabase/   migrations and project config (the project itself is hosted)
└── oelala-gpuvenv/    the python virtualenv both the backend and ComfyUI run from
```

The point of the split is that a deployment's data never lives inside its source tree: a clone
stays faithful, `git status` stays a deployment signal, and the code directory can be replaced
without touching a byte of user data.

## Prerequisites

- `git`, and the network access your remote needs;
- `npm` (Node 20+; CI runs Node 24);
- a python virtualenv at `<CENTER>/oelala-gpuvenv` — see [The GPU venv](#the-gpu-venv). The
  installer deliberately does not create it;
- the external services the deployment talks to (Supabase project, MinIO, optionally RunPod and
  Stripe) and their keys.

## Install

The order below matters: preflight refuses a `--venv` that does not exist yet, and the center
itself is created by the installer, so the virtualenv cannot be in place before the first run.

```bash
# 1. read the plan first — without --apply nothing is created, fetched or installed
./deploy/install-center.sh --center <CENTER>

# 2. create the layout and the code clone (no dependencies yet)
./deploy/install-center.sh --center <CENTER> --skip-backend --skip-frontend --apply

# 3. create a fresh virtualenv at <CENTER>/oelala-gpuvenv — its FINAL path. Do not copy an
#    existing virtualenv: bin/pip and console scripts embed absolute paths to the original
#    environment. Reproduce the approved Python/CUDA package set as described in "The GPU venv".

# 4. install the dependencies into it, and build the frontend
./deploy/install-center.sh --center <CENTER> --venv <CENTER>/oelala-gpuvenv --apply
```

Re-running any of those is safe: every step reports what it skipped. If you would rather not split
the run, `--venv` may be omitted entirely — the dependency step is then skipped and you install into
the venv yourself.

What each step does, and what it skips when already done:

| step | behaviour |
|---|---|
| layout | creates the six directories; reports the ones that already exist |
| application code | `git clone` on first run, `git pull --ff-only` afterwards; **refuses** to touch a clone with local changes |
| backend dependencies | `pip install -r requirements.txt` and `requirements-web.txt` into `--venv`; skipped entirely when no `--venv` is given |
| frontend | `npm ci` then `npm run build` — the build is what the frontend unit serves |
| configuration | copies `.env.example` to `.env` **only if `.env` is absent**; never overwrites |

Useful flags: `--skip-code`, `--skip-backend`, `--skip-frontend`, `--repo`, `--branch`.

Exit codes: `0` success (or plan printed), `2` usage error, `3` failed preflight, **`4` a step
failed while running** (the child tool's own message is above the summary line; its status is
preserved in the text, not in the exit code).

## The GPU venv

The virtualenv is the one piece that is **not** created by a script, because it holds CUDA builds
that were chosen deliberately and a wrong wheel is expensive to discover at runtime. Two facts
govern moving it:

1. The existing venv is commonly **immutable** (`chattr +i`) precisely so that an accidental delete
   cannot take the production services down. Find out *which* path carries the flag before
   unlocking — it may be the venv directory itself or its parent, and unlocking the wrong one leaves
   the delete failing with `Operation not permitted`:

   ```bash
   lsattr -d <OLD_VENV> <OLD_VENV_PARENT>    # shows the immutable ('i') attribute per path
   sudo chattr -i <THE_PATH_THAT_SHOWS_i>    # explicit, operator-approved step
   ```
2. Three units share it — backend, frontend and ComfyUI — so repointing it is a joint change, not a
   per-service one.

Replacing it, in order: unlock, build the replacement at its final path with the approved Python,
package versions and CUDA wheels (**do not copy the virtualenv** — a copied `bin/pip` and console
scripts still point at the original environment), repoint the units, restart, verify a real
generation, and only then remove the old copy (unlocking that too if needed). Keep the original
until the new one serves.

## Configuration

Copy `.env.example` (the installer does this) and fill in the real values. The minimum a deployment
must set is the Supabase pair, the MinIO pair and the session secret; everything else has a
documented default. To keep data out of the checkout, also set the runtime layout keys —
`docs/CONFIGURATION.md` lists all eleven with their semantics.

Two rules that are enforced rather than merely advised: no secrets in the repository, and no real
host paths in committed templates.

## The systemd units

Each unit needs three things pointed at the new layout:

```
WorkingDirectory   <CENTER>/oelala-prd/src/backend      (backend; src/frontend for the frontend unit)
EnvironmentFile    <CENTER>/oelala-prd/.env             (backend)
ExecStart          <CENTER>/oelala-gpuvenv/bin/<entry>  (the venv the service runs from)
```

`comfyui` takes `WorkingDirectory <CENTER>/oelala-comfy` and the same venv. `minio` keeps its own
service account and takes `MINIO_VOLUMES` from its environment file.

After editing any unit file, reload the unit definitions before restarting — otherwise systemd
keeps its cached copy and the service can keep starting from the old checkout or virtualenv:

```bash
systemctl daemon-reload          # system units; use `systemctl --user daemon-reload` for user units
```

## Deploy runbook

```bash
set -euo pipefail   # stop at the first failure; never restart after an incomplete deploy

# 1. code
git -C <CENTER>/oelala-prd pull --ff-only

# 2. dependencies — only when a requirements file or the lockfile changed.
#    Both files: the installer installs requirements.txt AND requirements-web.txt, so a deploy
#    that skips the second one leaves web dependencies stale (or half-downgraded on rollback).
<CENTER>/oelala-gpuvenv/bin/pip install -r <CENTER>/oelala-prd/requirements.txt
[ -f <CENTER>/oelala-prd/requirements-web.txt ] \
  && <CENTER>/oelala-gpuvenv/bin/pip install -r <CENTER>/oelala-prd/requirements-web.txt
npm --prefix <CENTER>/oelala-prd/src/frontend ci

# 3. frontend build (the unit's ExecStartPre rebuilds too, but do it explicitly to see errors)
npm --prefix <CENTER>/oelala-prd/src/frontend run build

# 4. reload units if they changed, then restart backend first, and verify before the frontend
systemctl daemon-reload
systemctl restart oelala-backend \
  && curl -fsS localhost:7998/health \
  && systemctl restart oelala-frontend \
  && curl -fsS -o /dev/null -w '%{http_code}\n' localhost:5174/
```

**Verify, do not assume:** `/health` must report the compute backends, the units must be `active`,
and the backend log must be free of `ERROR`/`Traceback` lines since the restart.

### Rollback

Every deploy is a fast-forward of a clone, so rollback is a checkout plus a restart:

```bash
set -euo pipefail   # stop at the first failure; never restart after an incomplete rollback

git -C <CENTER>/oelala-prd reset --hard <PREVIOUS_SHA>
# if deps moved — both files, as in the deploy step
<CENTER>/oelala-gpuvenv/bin/pip install -r <CENTER>/oelala-prd/requirements.txt
[ -f <CENTER>/oelala-prd/requirements-web.txt ] \
  && <CENTER>/oelala-gpuvenv/bin/pip install -r <CENTER>/oelala-prd/requirements-web.txt
npm --prefix <CENTER>/oelala-prd/src/frontend ci
npm --prefix <CENTER>/oelala-prd/src/frontend run build
systemctl restart oelala-backend oelala-frontend
```

Roll the **code** back before you roll dependencies back: a dependency downgrade (torch especially)
is the expensive, riskier half. If the rollback spans a schema change, the database is the thing to
think about first — migrations are human-gated for exactly that reason.

## Troubleshooting

| symptom | first thing to check |
|---|---|
| unit exits immediately | `ExecStart` venv path, `EnvironmentFile` present, `WorkingDirectory` exists |
| `/health` fine but media 404s | the runtime layout keys — media may still point inside the old checkout |
| frontend serves a stale bundle | the unit's `ExecStartPre` build, then a hard refresh |
| `pip install` pulls a different CUDA build | you installed `requirements.txt` without the venv's own pins; restore from `pip freeze` and reinstall selectively |
| broken symlinks after a move | audit them rather than recreating: a symlink into a deleted path is debris, not configuration |
