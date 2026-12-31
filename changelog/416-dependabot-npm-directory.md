### Fixed
- Dependabot's npm updater in `.github/dependabot.yml` now scans `directory: "/src/frontend"` (where `package.json` and `package-lock.json` live) instead of the non-existent `/frontend` directory, so the scheduled weekly npm dependency updates run for the frontend manifests.
