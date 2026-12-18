### Changed

- `docs/OELALA_LOOP.md` now delegates the standard rules (shared/user `AGENTS.md`, repository
  `AGENTS.md`, run prompt) instead of repeating them: the duplicated hard-stop list,
  merge-readiness restatement, waiting-window values, repo-conventions section and stale schedule
  defaults are removed. Loop-specific procedures (worktree protocol, PR/issue/roadmap phases,
  merge mechanics, report format, scheduling) remain.
- Also removed the loop-specific rules that contradicted the standard rules: the expanded
  review commands (now exactly `/review` from the committer account after the last commit),
  the "waiting for a human review or merge" rule, always leaving answer threads open, and the
  conflicting GPU-venv row. The environment rows now use the `$PRD` form.
