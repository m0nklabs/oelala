#!/usr/bin/env bash
#
# Provision the oelala production layout ("the center").
#
# Creates one directory per concern, clones the application code into oelala-prd, installs
# the backend and frontend dependencies, and seeds the config from .env.example. Safe to
# re-run: every step checks first and reports what it skipped.
#
# SAFETY: without --apply this script only prints the plan. Nothing is created, fetched or
# installed until you pass --apply, so a first run on a live host cannot surprise you.
#
#   ./deploy/install-center.sh                       # show the plan for $HOME/oelala-center
#   ./deploy/install-center.sh --center /path --apply # do it
#
set -eEuo pipefail

# A failing step must not surface as the child tool's own status (128 for git, 1 for pip, ...)
# when the usage text documents 0/2/3: map it to one code the operator can switch on.
trap 'status=$?; printf "\nFAILED: a step exited %s — see the message above\n" "$status" >&2; exit 4' ERR

CENTER="${HOME}/oelala-center"
REPO_URL="https://github.com/m0nklabs/oelala.git"
BRANCH="main"
VENV=""
APPLY=0
SKIP_BACKEND=0
SKIP_FRONTEND=0
SKIP_CODE=0

# Subdirectories, in the order the guide documents them.
CONCERNS=(oelala-prd oelala-comfy oelala-data oelala-minio oelala-supabase oelala-gpuvenv)

usage() {
  cat <<'EOF'
Usage: install-center.sh [options]

  --center PATH      where the layout lives            (default: $HOME/oelala-center)
  --repo URL         git remote to clone               (default: the public repo)
  --branch NAME      branch to check out               (default: main)
  --venv PATH        python virtualenv for the backend (default: none — deps are skipped)
  --skip-code        do not clone or update the application code
  --skip-backend     do not touch python dependencies
  --skip-frontend    do not install or build the frontend
  --apply            actually make the changes (default: print the plan and stop)
  -h, --help         this text

Exit codes: 0 success (or plan printed), 2 usage error, 3 failed preflight,
            4 a step failed at runtime (the child tool's message is above this line).
EOF
}

log()  { printf '%s\n' "$*"; }
step() { printf '\n== %s\n' "$*"; }
plan() { printf '   would: %s\n' "$*"; }
warn() { printf '   WARNING: %s\n' "$*" >&2; }

die() { printf 'ERROR: %s\n' "$*" >&2; exit 2; }

# Run a command when --apply is set, otherwise describe it.
do_it() {
  local description="$1"; shift
  if [ "$APPLY" -eq 1 ]; then
    printf '   running: %s\n' "$description"
    "$@"
  else
    plan "$description"
  fi
}

# Read the value of an option, refusing to run on with a bash parameter error:
# the documented contract is exit 2 + usage text, not whatever ${2:?} produces.
need_value() {
  if [ $# -lt 2 ] || [ -z "${2:-}" ]; then
    printf 'option %s needs a value\n\n' "$1" >&2
    usage >&2
    exit 2
  fi
  # `--center --skip-code --apply` would otherwise set the center to "--skip-code".
  case "${2}" in
    --*)
      printf 'option %s needs a value, but got the option %s\n\n' "$1" "${2}" >&2
      usage >&2
      exit 2
      ;;
  esac
}

while [ $# -gt 0 ]; do
  case "$1" in
    --center)   need_value "$@"; CENTER="$2"; shift 2 ;;
    --repo)     need_value "$@"; REPO_URL="$2"; shift 2 ;;
    --branch)   need_value "$@"; BRANCH="$2"; shift 2 ;;
    --venv)     need_value "$@"; VENV="$2"; shift 2 ;;
    --skip-code)     SKIP_CODE=1; shift ;;
    --skip-backend)  SKIP_BACKEND=1; shift ;;
    --skip-frontend) SKIP_FRONTEND=1; shift ;;
    --apply)    APPLY=1; shift ;;
    -h|--help)  usage; exit 0 ;;
    *)          printf 'unknown option: %s\n\n' "$1" >&2; usage >&2; exit 2 ;;
  esac
done

APP_DIR="${CENTER}/oelala-prd"

# Resolve the longest existing prefix of a path physically, then re-append the part that does
# not exist yet. `cd && pwd -P` alone cannot do that (the path may not exist), and a textual
# dirname walk follows the *link's text*, so `<symlink-to-a-subdir>/newcenter` looked outside a
# checkout whose .git sits one level above the link's target.
resolve_physical() {
  local path="$1" tail=""
  while [ -n "$path" ] && [ "$path" != "/" ] && [ "$path" != "." ] && [ ! -e "$path" ]; do
    tail="/$(basename "$path")${tail}"
    path=$(dirname "$path")
  done
  local base
  if base=$(cd "$path" 2>/dev/null && pwd -P); then
    printf '%s%s\n' "$base" "$tail"
  else
    printf '%s\n' "$1"
  fi
}

preflight() {
  step "preflight"
  local missing=0
  # A missing prefix followed by ".." cannot be checked safely by a textual ancestor walk:
  # `/tmp/new/../checkout/center` hides the checkout until `mkdir -p` creates `new`.
  case "/${CENTER}/" in
    */../*)
      warn "--center must not contain '..' path components; pass a normalized path"
      exit 3
      ;;
  esac
  if [ "$SKIP_CODE" -eq 0 ]; then
    command -v git >/dev/null 2>&1 || { warn "git is not installed (clone); use --skip-code"; missing=1; }
  fi
  if [ "$SKIP_FRONTEND" -eq 0 ]; then
    command -v npm >/dev/null 2>&1 || { warn "npm is not installed (frontend); use --skip-frontend"; missing=1; }
  fi
  if [ "$SKIP_BACKEND" -eq 0 ] && [ -n "$VENV" ]; then
    [ -x "${VENV}/bin/python" ] || { warn "no python at ${VENV}/bin/python"; missing=1; }
  fi
  # The layout must not live inside another checkout: that would recreate the exact
  # code-and-data-in-one-tree problem this layout exists to remove. Check the center
  # itself AND every ancestor — `--center <checkout>/center` is the easy mistake.
  if [ -e "${CENTER}/.git" ]; then
    warn "${CENTER} is itself a git checkout; pick a plain directory"
    missing=1
  fi
  local probe previous
  # Physical, not logical: with a logical `pwd`, a --center that is itself a symlink into a
  # checkout made the walk ascend the link's textual ancestors and miss the checkout's .git.
  probe=$(resolve_physical "${CENTER}")
  # Explicit if, not `[ ] && ...`: under `set -e` a short-circuiting test is a silent exit
  # waiting to happen, which is exactly how this script once stopped after the layout step.
  if [ "${probe#/}" = "$probe" ]; then
    probe="$(pwd)/${probe}"          # relative → absolute, always
  fi
  while [ -n "$probe" ] && [ "$probe" != "/" ]; do
    if [ -e "${probe}/.git" ]; then
      warn "${CENTER} lives inside the checkout at ${probe}; pick a directory outside it"
      missing=1
      break
    fi
    previous="$probe"
    probe=$(dirname "$probe")
    # dirname of a relative path can return itself; never spin on it
    if [ "$probe" = "$previous" ] || [ "${probe#/}" = "$probe" ]; then
      break
    fi
  done
  [ "$missing" -eq 0 ] || exit 3
  # A concern directory that is a symlink defeats the whole point: `oelala-prd -> the production
  # checkout` would make the installer pull into the tree it is supposed to replace, and a linked
  # data/comfy directory would silently keep writing into the old layout.
  local linked=()
  local concern
  for concern in "${CONCERNS[@]}"; do
    if [ -L "${CENTER}/${concern}" ]; then
      linked+=("${concern} -> $(readlink "${CENTER}/${concern}")")
    fi
  done
  if [ ${#linked[@]} -gt 0 ]; then
    warn "these concern directories are symlinks; this layout is meant to have none:"
    printf '  %s\n' "${linked[@]}" >&2
    exit 3
  fi

  log "   ok (center: ${CENTER})"
}

create_layout() {
  step "layout"
  local missing=()
  for concern in "${CONCERNS[@]}"; do
    if [ -d "${CENTER}/${concern}" ]; then
      log "   present: ${concern}/"
    else
      missing+=("$concern")
    fi
  done
  for concern in "${missing[@]:-}"; do
    [ -n "$concern" ] || continue
    do_it "create ${CENTER}/${concern}" mkdir -p "${CENTER}/${concern}"
  done
  if [ "${#missing[@]}" -eq 0 ]; then
    log "   nothing to create"
  fi
}

sync_code() {
  step "application code"
  if [ "$SKIP_CODE" -eq 1 ]; then log "   skipped (--skip-code)"; return 0; fi
  if [ -d "${APP_DIR}/.git" ]; then
    # GIT_OPTIONAL_LOCKS=0 keeps `git status` from refreshing and writing .git/index during a
    # dry run: an mtime-only change is enough for git to refresh the index otherwise.
    if [ -n "$(GIT_OPTIONAL_LOCKS=0 git -C "$APP_DIR" status --porcelain)" ]; then
      warn "${APP_DIR} has local changes; not touching it. Commit or stash them first."
      # Stop here: continuing would let the dependency steps install from (and npm build
      # inside) the checkout that was just refused.
      return 1
    fi
    log "   present: clone at $(git -C "$APP_DIR" rev-parse --short HEAD)"
    do_it "fetch ${BRANCH} for ${APP_DIR}" git -C "$APP_DIR" fetch origin "refs/heads/${BRANCH}:refs/remotes/origin/${BRANCH}"
    if git -C "$APP_DIR" show-ref --verify --quiet "refs/heads/${BRANCH}"; then
      do_it "check out ${BRANCH} in ${APP_DIR}" git -C "$APP_DIR" switch -- "$BRANCH"
    else
      do_it "create ${BRANCH} in ${APP_DIR}" git -C "$APP_DIR" switch --create "$BRANCH" "origin/${BRANCH}"
    fi
    do_it "fast-forward ${APP_DIR} to ${BRANCH}" git -C "$APP_DIR" merge --ff-only "origin/${BRANCH}"
  else
    do_it "clone ${REPO_URL} into ${APP_DIR}" git clone --branch "$BRANCH" "$REPO_URL" "$APP_DIR"
  fi
}

install_backend() {
  step "backend dependencies"
  if [ "$SKIP_BACKEND" -eq 1 ]; then log "   skipped (--skip-backend)"; return 0; fi
  if [ ! -e "${APP_DIR}/.git" ]; then
    log "   skipped: no clone at ${APP_DIR} (run without --skip-code first)"
    return 0
  fi
  if [ -z "$VENV" ]; then
    log "   skipped: no --venv given. Point it at the deployment virtualenv, e.g."
    log "            --venv ${CENTER}/oelala-gpuvenv"
    log "   Note: this script does not create the virtualenv. Moving the existing shared GPU"
    log "         venv needs it unlocked (chattr -i) and the units repointed — see docs/INSTALL.md."
    return 0
  fi
  do_it "install requirements into ${VENV}" "${VENV}/bin/pip" install -r "${APP_DIR}/requirements.txt"
  if [ -f "${APP_DIR}/requirements-web.txt" ]; then
    do_it "install web requirements into ${VENV}" "${VENV}/bin/pip" install -r "${APP_DIR}/requirements-web.txt"
  fi
}

install_frontend() {
  step "frontend"
  if [ "$SKIP_FRONTEND" -eq 1 ]; then log "   skipped (--skip-frontend)"; return 0; fi
  if [ ! -e "${APP_DIR}/.git" ]; then
    log "   skipped: no clone at ${APP_DIR} (run without --skip-code first)"
    return 0
  fi
  local fe="${APP_DIR}/src/frontend"
  if [ -d "${fe}/node_modules" ]; then
    log "   present: node_modules (npm ci refreshes it from the lockfile)"
  fi
  do_it "npm ci in ${fe}" npm --prefix "$fe" ci
  do_it "build the frontend (vite)" npm --prefix "$fe" run build
}

seed_config() {
  step "configuration"
  if [ -f "${APP_DIR}/.env" ]; then
    log "   present: ${APP_DIR}/.env (left untouched)"
    return 0
  fi
  if [ ! -f "${APP_DIR}/.env.example" ]; then
    if [ "$APPLY" -eq 1 ]; then
      warn "no .env.example in the checkout; nothing to seed"
      return 0
    fi
    plan "copy .env.example to .env once the clone exists"
    return 0
  fi
  do_it "copy .env.example to .env (fill in the real values)" cp "${APP_DIR}/.env.example" "${APP_DIR}/.env"
  log "   then edit ${APP_DIR}/.env — see docs/CONFIGURATION.md"
}

summary() {
  step "summary"
  log "   center:  ${CENTER}"
  log "   code:    ${APP_DIR}"
  log "   next:    fill ${APP_DIR}/.env, then start the services"
  log "            (see docs/INSTALL.md for the systemd units and the rollback)"
  if [ "$APPLY" -eq 0 ]; then
    log ""
    log "   Plan only — nothing was changed. Re-run with --apply to execute."
  fi
}

preflight
create_layout
sync_code
install_backend
install_frontend
seed_config
summary
