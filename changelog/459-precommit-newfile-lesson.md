### Changed

- Recorded the pre-commit hook gate for every new/changed file in `AGENTS.md` (synced to `CLAUDE.md`
  and `.goosehints`): end with a single trailing newline and pass the repo's real pre-commit hooks
  (`end-of-file-fixer`, `trailing-whitespace`, `ruff`/`ruff-format`, `sync-agent-docs`) before
  pushing, because CI's required `Pre-commit checks` job fails when they modify files. Evidence:
  PR #453 head `e98dd71` failed run 53057417236, fixed at `ad8f7f5`; PR #451 changelog EOF failure
  164295105925, fixed at `5fa95e7` (#459).
