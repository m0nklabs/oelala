### Fixed

- `deploy/runpod-minimax-h3/deploy.sh` and `scripts/apply_runpod_endpoint_defaults.py` now resolve
  the deployment env file with the same precedence as the backend: `OELALA_ENV_FILE` when set (a
  missing override fails clearly), otherwise the checkout's `.env` (#440).
- `deploy.sh` exports the resolved `RUNPOD_API_KEY` and `OELALA_ENV_FILE` to the endpoint-defaults
  step, so a deploy whose env file is a sibling of the checkout completes the template update and
  endpoint defaults in one run (#440).
- A present env file without `RUNPOD_API_KEY` now fails with the script's
  `RUNPOD_API_KEY not found` message instead of exiting silently under `set -e` (#440).

### Changed

- Documented the `OELALA_ENV_FILE` precedence for the RunPod deploy scripts in
  `docs/CONFIGURATION.md`, `docs/RUNPOD_NEW_ENDPOINT_CHECKLIST.md` and `docs/RUNTIME_LAYOUT.md`
  (#440).
