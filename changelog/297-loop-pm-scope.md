### Changed

- The development loop is scoped as a project manager rather than a pull-request repair desk. A
  **project survey** runs before anything else each time — the complete backlog (paginated
  oldest-first, because `gh issue list --limit N` returns the newest N), the open pull requests and
  their review state, the base SHA, CI and the production services — and every open issue gets a
  verdict line: actionable, needs a decision, blocked by #N, covered by PR #N, or done with an
  evidence link.
- The queue is **ranked**, not listed; a ranking that is unchanged for three runs is itself a
  finding.
- The budget rule that forbade opening a pull request while three were already open is replaced. It
  produced two weeks of pull-request-only runs while ten issues waited, and one of them (#226) took
  a single run to close. Issue work now continues alongside a pull-request queue that is waiting for
  a human, with the loop's own open-PR count capped at six instead.
- Issue triage is mandatory every run, with the preference order (hard-rule violation → unblocks
  another issue → testable contract) and a conflict rule: never implement in the same files as an
  open pull request's pending findings.
- Both survey inventories paginate. `gh issue list --limit N` returns the newest N and `gh pr list`
  defaults to 30, so in a busy repository the items that have waited longest — exactly those the
  survey exists to catch — silently drop out of the table and out of the same-file conflict check.
- The loop worktree moved to `$HOME/oelala-hq/oelala-loop`, inside the production home, and is a
  git worktree of `oelala-prd` rather than a second clone: one object store, two checkouts, and
  the separate `oelala-loop` checkout no longer exists. `OELALA_LOOP_WT` still overrides the path.
- The loop no longer keeps its own checkout. The deployment checkout is the only persistent copy
  of the code, on `main`; each run works in a **throwaway worktree** next to it and removes it on
  every exit path, which is what the scratch rule asks for. The test environment is that checkout's
  `.venv` (a virtualenv cannot be relocated, and a worktree is not worth one).
