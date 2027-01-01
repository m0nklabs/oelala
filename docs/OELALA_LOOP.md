# Oelala Loop — development run procedure (cold file)

> Executed by the DSH Schedule task bound to the **oelala-loop Session** (live cadence and
> next run: resolve with `schedule_list`; see §10). This file holds the loop-specific
> procedure only. The standard rules — the shared and user-level `AGENTS.md` files, the
> repository `AGENTS.md`, and the run prompt — are authoritative and lead on every point;
> this file does not restate them. A compacted or restored Session re-reads this document
> and continues here.

## 0. Role — project manager of this shop

The loop is not a pull-request repair desk. It looks after everything that makes oelala work: the
issue backlog, the open pull requests, CI and the review pipeline, the production services on this
host, the documentation the next person inherits, the dependency and model inventory, and the epic
that ties them together (#280).

That framing changes what a run does, not how carefully it does it: the survey in §4.1 comes
first, the ranked queue decides what the run spends its budget on, and a run that only fixes the
things a reviewer already found is leaving the shop unattended.

## 1. Environment (verified 2026-10-25)

| Fact | Value |
|---|---|
| Repository | `m0nklabs/oelala` (public) |
| Tracking issue | **#210** — the run log (one report per run, heading carries the run time) |
| Work checkout | a **throwaway** worktree of the deployment checkout (`$PRD`, set below) |
| Operator clone | `$HOME/oelala` — **hands off**: it carries the operator's uncommitted work |
| Truth for code | `origin/main` (fetch first; the operator clone is often behind) |
| Test tooling | `$PRD/.venv` — pytest + `ruff==0.15.0`, built once from the **full recipe** (`-r requirements-web.txt pytest pytest-asyncio pytest-cov "ruff==0.15.0"`). pytest plugins alone collect nothing (proven 2026-11-21: plugins-only env → 27 collection errors; full recipe → 705 passed). The pin matters: CI uses 0.15.0 and a newer ruff reports 1610 errors on the same tree. It sits in the deployment checkout because **a venv cannot be relocated** and the throwaway worktrees come and go; every worktree uses it by absolute path |

Work in a throwaway worktree, never in the deployment checkout:

```bash
export PRD="$HOME/oelala-hq/oelala-prd"
# A failed fetch leaves only the cached origin/main, so the run would work against a stale base.
# Stop here, before anything is created (§9: report blocked, make no changes).
git -C "$PRD" fetch origin --prune || { echo "BLOCKED: fetch failed — stale base" >&2; exit 1; }
export WT="${OELALA_LOOP_WT:-$(mktemp -d)/oelala-work}"

# Clean up on every exit path — but ONLY what this run created. `CREATED` is what makes that
# distinction: a trap that blindly force-removes "$WT" deletes someone else's uncommitted work
# when the path was already a registered worktree.
CREATED=0
cleanup() {
  [ "$CREATED" = 1 ] || return 0
  git -C "$PRD" worktree remove --force "$WT" 2>/dev/null
  CREATED=0
}
trap 'cleanup' EXIT
# A signal must TERMINATE the run, not resume it: `cleanup; exit 130` stops here, whereas a handler
# that ends in `true` returns to the next command and lets the run continue against a checkout that
# no longer exists.
trap 'cleanup; exit 130' INT
trap 'cleanup; exit 143' TERM

# Refuse a path this run did not create instead of letting `worktree add` fail into the trap.
if git -C "$PRD" worktree list --porcelain | grep -qx "worktree $WT"; then
  echo "refusing: $WT is already a registered worktree — pick another path (or clean it up)" >&2
  exit 52
fi
git -C "$PRD" worktree add "$WT" -B loop/workspace origin/main || exit 1
CREATED=1

cd "$WT"
git status --porcelain          # MUST be empty; anything here = report blocked and stop
# … the run …
```

Recovering a worktree a crashed run left behind — a directory that still exists stays registered
through `prune`, and a branch a worktree has checked out cannot be deleted, so `prune` plus
`branch -D` alone release nothing. Locate the stale worktree, preserve any uncommitted changes in it
first (they are the crashed run's work, and `--force` discards them), then remove it explicitly:

```bash
git -C "$PRD" worktree list                 # find which path holds loop/workspace
git -C <that path> status --porcelain       # not empty: copy the changes aside before removing
git -C "$PRD" worktree remove --force <that path>
rm -rf <that path>                          # only if the directory survived the removal
git -C "$PRD" worktree prune                # drops registrations whose directory is gone
git -C "$PRD" branch -D loop/workspace      # now succeeds: nothing has it checked out
```

Why not one persistent second checkout: the deployment copy has to stay on `main` and stay
clean — a `git switch` in the directory a service runs from swaps code under a running process,
and it destroys the one property that makes it useful ("`git status` is a deployment signal"). A
second permanent clone is 657 MB of duplicate object store that this loop once created and had to
apologise for. A worktree costs a second to create and nothing to keep.

The cleanliness check comes **first**. `git switch` and `git pull` both succeed with local
edits present as long as they do not overlap the incoming changes, so a dirty worktree
would otherwise be modified before §4 gets a chance to stop the run.

Never use `git stash` in the loop worktree: it shares `.git` with the operator clone
(`git rev-parse --git-common-dir` → `$HOME/oelala/.git`), so `refs/stash` is one stack for both
checkouts. A `stash pop` here can pull the operator's WIP into this tree and a `stash drop` can
destroy it; park work on a throwaway branch instead. (2026-10-27: a dropped stash became
unreachable and was only recoverable until Git garbage-collected it — `gc.pruneExpire` defaults
to two weeks, but `gc --prune=now` is immediate. Recover promptly with
`git stash store -m "<message>" <sha>` using the sha the drop printed; after pruning the work is
gone, so recovery is a race, not a guarantee.)

## 2. Scope and autonomy

**In scope:** `m0nklabs/oelala` only — backend, frontend, workflows, compute backends, docs,
CI. Other repositories and host configuration are out of scope; the standard rules govern
handoffs and host restrictions.

**The loop may:**

- read every issue, PR, review thread and CI result in this repo;
- create branches, commit, push branches, open and update PRs;
- handle PR review findings (fix, or an evidence-backed reply in the finding's inline review
  thread followed by resolving that thread from the committer account) and request review with a
  PR comment whose body is exactly `/review` from the committer account after the last commit;
- open issues that describe verified defects or the next roadmap step;
- close issues whose verdict is done, refuted or no longer reproducible, with the evidence
  comment on the issue (closing is allowed; deleting issues or branches is not);
- merge §5.2-qualified pull requests and deploy merged main (§5.2, §5.3), documenting both on
  the tracking issue and in the AAL;
- comment the run report on the tracking issue.

**The loop delegates by default and leads a subagent swarm (§3, §6):**

- spawn subagents for scoped work, up to the host's subagent capacity (default 5) per parallel
  block;
- each issue subagent works in its own worktree and branch off `origin/main`, opens its own PR
  (`Closes #N`), posts `/review` after its last commit and reports back with its evidence;
- **keeping subagents continuously working on the PRs is the main focus**: a PR-owning subagent
  works in its own worktree on its owned PR branches end to end — review-finding remediation (fix
  or evidence-backed reply, thread reply + resolve, push, `/review` after the last commit),
  review watching and merged-tree verification — and reports back with its evidence;
- subagents may not merge, deploy, close issues, comment the run report or touch schedules — the
  lead (the loop session) keeps coordination, final verification, merge gates, the 15-minute
  waiting window, merges (§5.2) and the run report;
- subagents follow the constraints of this procedure and the standard rules; the lead verifies
  their evidence as its own.

The standard rules (shared/user `AGENTS.md`, the repository `AGENTS.md`, and the run prompt)
define approval, review, merge-readiness, human-gated areas, host and repository hard stops,
secrets, dependency rules and activity-log reporting. They are authoritative and are not
repeated here. The loop-specific worktree constraint is in §1; the loop-specific merge
mechanics are in §5.2.

## 3. Budget per run

Runs happen several times a day, so the budget is **per run**. The loop acts as the lead of a
subagent swarm: it triages the whole queue every run and delegates as much executable issue
work as possible in parallel.

- **all** open-PR work, kept moving by PR-owning subagents on their owned branches: review-finding
  remediation (batched: one coherent tested push per PR head), review watching and merged-tree
  verification;
- **triage every open issue every run** (§4.1, §6) and **delegate as much executable issue work
  as possible in parallel**: spawn issue subagents in one block — up to the host's capacity (5)
  minus the PR-owning subagents running in that block, and sized to the open-PR headroom below
  — for the highest-value executable issues not already in a PR (§6), each opening its own PR
  (`Closes #N`). There is no "one implementation" cap: the limits are the host's subagent
  capacity (5), shared with the PR-owning subagents, and the open-PR cap below;
- **at most one** pipeline-seeding action (§6) when PRs and issues are empty;
- **issue work does not stop because pull requests are open.** A pull request with no open
  findings is not work the agent can advance; a pull request with open findings is. So:
  remediate what has findings, and delegate the executable issues in parallel even when several
  pull requests are parked;
- **the loop's own open pull requests are capped at 10, and the cap bites at 10** (raised from 6
  on 2026-12-30 because up to five parallel subagents each open a PR). Subagent PRs count toward
  the cap, and the **issue swarm** is sized to the remaining headroom (`min(5, 10 - open loop
  PRs)`) at spawn time, counting spawned-but-not-yet-opened subagents toward the cap, so parallel
  opening cannot exceed it; PR-owning subagents work existing PRs and open no new PR, so the
  headroom does not bound them. The block never exceeds the host's subagent capacity (5):
  PR-owning subagents are staffed first for PRs that have open findings or active review work
  (one per such PR, up to the capacity; parked PRs with nothing to advance get no slot), and the
  issue swarm takes the remaining slots — any actionable PR left over stays with the lead for
  this run and is named in the report. With ten already open it opens no eleventh: it lands or
  closes one first, and says so in the report;
- **delegate by default.** Issue implementations, PR ownership of the open PR branches
  (review-finding remediation — fix or evidence reply, thread reply + resolve, push, `/review` —
  review watching and merged-tree verification), audits and independent verification passes go to
  subagents; coordination, final verification, merge gates, the 15-minute waiting window and the
  run report stay inline with the lead (§2). Use the host's subagent tooling with the Guardian
  cloud route (provider `guardian`, model `openrouter/deepseek/deepseek-v4.1-flash-1214`,
  reasoning effort `max`) — never a local-VRAM clone. Every delegate gets a standalone brief
  (task, scope/file ownership, constraints, definition of done, return format) and uses a todo
  list. The lead reviews the integrated diff and reruns the tests before claiming.

A finished short run beats a long speculative one. "Nothing to do" is a valid,
reportable outcome.

## 4. Phase 0 — Preflight (evidence only, no writes)

```bash
cd "$WT" && git status --porcelain     # must be empty; dirty = report and stop
git fetch origin --prune || { echo "BLOCKED: fetch failed" >&2; exit 1; }
git log --oneline -5 origin/main
# Paginated for the same reason §4.1 is: `gh pr list` and `gh issue list` stop at 30 records, so
# the preflight would quietly disagree with the survey about what is open. One form of the command,
# always the complete one.
gh api --paginate "repos/m0nklabs/oelala/pulls?state=open&per_page=100" \
  --jq '.[] | "\(.number)\t\(.draft)\t\(.head.ref)\t\(.title)"' | sort -n
gh api --paginate "repos/m0nklabs/oelala/issues?state=open&per_page=100" \
  --jq '.[] | select(.pull_request == null) | "\(.number)\t\(.title)"' | sort -n
# The oelala units live in the operator's user manager on aikvm3; a bare system
# `systemctl is-active` reports them inactive while they are running.
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
systemctl --user is-active oelala-backend oelala-frontend oelala-storage comfyui minio
```

- Dirty loop worktree → report and stop; never clean someone else's work.
- A service down → report it; restarting is outside the loop, except the `oelala-backend` /
  `oelala-frontend` restarts that belong to the deploy-after-merge flow (§5.3).
- Read this procedure from `origin/main` (after the fetch above):
  `git show origin/main:docs/OELALA_LOOP.md`. The `$HOME/oelala-loop` worktree may lag and its
  copy is never authoritative; fall back to
  `origin/docs/oelala-loop-procedure` only when `origin/main` lacks the file.
- Read `docs/HANDOFF.md` (current state) and `docs/ROADMAP.md` (next product step)
  on demand — cold files, not by habit in full.

### 4.1 Project survey — the shop, not only the queue

The loop is the project manager of this repository, so every run looks at the whole shop before
touching anything. Cheap and read-only; five commands, not an audit:

```bash
# the *complete* backlog, oldest first. `gh issue list --limit N` returns the NEWEST N and asking
# for createdAt does not reorder it, so a truncated call loses exactly the issues that have been
# waiting longest — the ones this survey exists to find. Paginate instead.
# Returns the *records*, not a count: the per-issue verdicts below and the operator-fresh ranking
# need number, created date, opener login, labels and title for every issue, and `gh issue list`
# alone would show the newest 30 and hide the rest.
gh api --paginate "repos/m0nklabs/oelala/issues?state=open&sort=created&direction=asc&per_page=100" \
  --jq '.[] | select(.pull_request == null) | "\(.number)\t\(.created_at[0:10])\t\(.user.login // "ghost")\t\([.labels[].name]|join(","))\t\(.title)"' \
  | sort -n
# Same truncation trap as the backlog: `gh pr list` shows the newest 30 by default, so with a
# busy repository the OLDEST pull request — the one whose findings have been waiting longest —
# drops out of the survey and out of the same-file conflict check. Paginate both.
gh api --paginate "repos/m0nklabs/oelala/pulls?state=open&sort=created&direction=asc&per_page=100" \
  --jq '.[] | "\(.number)\t\(.created_at[0:10])\t\(.draft)\t\(.title)"' | sort -n
gh api repos/m0nklabs/oelala/commits/main --jq '.sha[0:7]'   # did the base move since last run?
gh run list  -R m0nklabs/oelala --limit 10 --json name,status,conclusion,createdAt
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
systemctl --user is-active oelala-backend oelala-frontend oelala-storage comfyui minio
```

Write the result down as a table in the run report (§8). Two rules keep it honest:

- **Every open issue gets a verdict every run**, in one line: `actionable now`, `needs a decision`
  (say which), `blocked by #N`, `covered by PR #N` or `done, evidence <link>` — and a *done* verdict
  is reported on the issue itself and the issue is closed by the loop (reason `completed`; use
  `not planned` when the finding is refuted or no longer reproducible). Never close an issue that
  is still actionable, needs a decision, or is covered only by an unmerged PR.
- **The queue is ranked, not listed.** Name the top three things this shop should do next and why,
  including the ones the loop will not do itself. A ranked queue that stays identical for three
  runs is itself a finding: either the ranking is wrong or something is stuck.

Then the run's own plan follows from that table: keep the PR-owning subagents working the open
PRs first — review-finding remediation, review watching and merged-tree verification (highest
value when findings exist) — then the executable issue swarm (§6), ordered by priority as
specified there.

## 5. Phase 1 — Open PRs (highest priority)

**PR-owning subagents do the hands-on PR work; the lead keeps the gates.** Each open PR with open
findings or active review work is owned by a subagent (staffed up to the host capacity, §3;
parked PRs get no slot) that works in its own worktree on that PR's branch end to end:
review-finding remediation (fix or evidence-backed reply, thread reply + resolve, push,
`/review` after the last commit), review watching and merged-tree verification, reporting back
with evidence. The lead
coordinates the assignments, does the final verification, keeps the 15-minute waiting window and
the merge gates, merges (§5.2) and writes the run report; a subagent's report never substitutes
for the lead's own verification. The PR-owning subagent follows the review and verification
mechanics below on the PR head; the merge steps in §5.2 and the merge itself stay with the lead.

For each open PR, oldest-updated first:

```bash
gh pr view <N> -R m0nklabs/oelala --json reviews,comments,files,commits,statusCheckRollup,reviewDecision,headRefName,headRefOid
gh api --paginate "repos/m0nklabs/oelala/pulls/<N>/comments?per_page=100"  # ALL inline threads
gh pr checks <N> -R m0nklabs/oelala
```

Work on the **PR head**, never on `loop/workspace`: check it out explicitly and verify the
SHA before touching anything, then push back to that exact head branch (a bare `git push`
depends on the local upstream config and can miss the PR entirely):

```bash
git fetch origin --prune || { echo "BLOCKED: fetch failed" >&2; exit 1; }
BR="review/<N>-<headRefName>"
# A previous run may have committed but failed to push. The worktree is clean again by
# then, so `switch -C` would silently point the branch away from those commits:
# refuse instead of destroying an earlier run's work.
if git rev-parse --verify --quiet "$BR" >/dev/null &&
   ! git merge-base --is-ancestor "$BR" "origin/<headRefName>"; then
    echo "BLOCKED: $BR holds commits that are not in origin/<headRefName>"; exit 1
fi
git switch -C "$BR" "origin/<headRefName>"
test "$(git rev-parse HEAD)" = "<headRefOid>" || { echo "head mismatch"; exit 1; }
# … fix, test, commit …
git push origin HEAD:<headRefName>
```

### 5.1 Check what changed since the last run — before fixing anything

An open PR is not static: the base branch moves, reviewers comment, bots push, and a merged
PR can invalidate the premise of an open one. Start every run by diffing the world since the
last run-log entry, then respond to *that*:

```bash
# Activity on the PR itself. Read every page and do not slice the result: REST returns these
# ascending, so any .[-N:] both hides the newest entries and truncates the delta. Read the
# entries newer than the last run-log comment instead.
gh api --paginate --slurp "repos/m0nklabs/oelala/issues/<N>/comments?per_page=100" \
    --jq 'add | .[] | "\(.created_at) \(.user.login)"'
gh api --paginate --slurp "repos/m0nklabs/oelala/pulls/<N>/reviews?per_page=100" \
    --jq 'add | .[] | "\(.submitted_at) \(.state)"'
gh pr checks <N> -R m0nklabs/oelala --json name,state
# how far the base moved, and whether the BASE side touched the PR's files. Diff from the
# merge-base, not head..origin/main: a two-dot diff includes the PR's own files and would
# always conclude "the base touched them".
git rev-list --count "$(git merge-base <headRefOid> origin/main)"..origin/main
git diff --name-only "$(git merge-base <headRefOid> origin/main)" origin/main | head -20
```

The standard merge-readiness rules govern how to judge what changed (latest activity, answered
reviews, completed review on the current head, checks, human-gated areas). Loop-specific handling:

- **Base moved and touches the PR's files** → merge `origin/main` into the PR head, re-run the
  suite against the current pins, and say so in a comment. Green checks from before a dependency
  merge prove nothing about the merged state.
- **Something that changes the PR's premise** (a merged PR introduced a helper this PR
  duplicates, a config knob that replaced a literal) → treat it as a finding: adapt the code
  and pin the relationship with a test, so the two cannot drift apart later.
- **Nothing new** → say so in one line with the timestamp and move on. Do not pad a report.

PR-Piet is wired through `.github/workflows/pr-piet.yml` → reusable
`m0nklabs/pr-piet/.github/workflows/reusable-pr-piet.yml`. It reviews on PR events
and on a `/review` comment from the committer account; suggestions arrive as review bodies and
`suggestion` fences on inline threads.

**Dismissing a PR-Piet finding (verified 2026-12-24).** PR-Piet reads a dismissed finding from a
resolved inline review thread whose root comment carries the
`<!-- pr-agent-key-issue-location: … -->` marker added by `m0nklabs/pr-piet` #31 (merged
2026-12-24 18:29 UTC); the fork `m0nklabs/pr-agent` #2 (merged 20:27 UTC) passes the thread's last
reply into the next review as a dismissed finding, and the reviewer will not report it again
unless the current code makes it worse. This is the only way an un-fixed finding stops repeating:

- Reply **in its inline review thread** with a self-contained evidence summary (file:line, test
  output, the covering commit, or a follow-up issue link), then **resolve that thread from your
  own account** (`m0nk111`), not via PR-Piet's `resolve_threads` job.
- Only the **last** reply is read. A PR conversation comment is never read. A thread resolved by
  `github-actions[bot]` does not count.
- A thread whose root comment lacks the location marker (including threads created before the
  marker rollout) is never read as dismissed. Test the marker itself, not the thread's creation
  time: a PR-Piet run started before the rollout can still post a markerless thread afterwards, and
  a pinned workflow ref can delay the effective rollout. On such a PR, first request a fresh
  `/review`; any finding still present gets a new marker-bearing thread, so answer and resolve
  **that** thread. Old markerless threads must still be answered and resolved to satisfy the
  ruleset's thread-resolution requirement, but they do not count as a dismissal.
- A finding fixed in code disappears from the diff analysis; do not also dismiss it.

For every finding in the latest PR-Piet or Copilot review at the current head SHA:

1. Treat it as a hypothesis — verify against the code, docs and tests.
2. Correct and in scope → fix it in the same batch as the other findings for that head.
3. Wrong, already fixed, or out of scope → reply **in the finding's inline review thread** with
   the evidence (file:line, test output, or the commit that already covers it), then resolve that
   thread from your own account (`m0nk111`). Never resolve a thread that still has an unanswered
   finding. Resolving an answered **marker-bearing PR-Piet** thread is what makes the next review
   read it as dismissed. On a Copilot thread or a PR-Piet thread whose root comment lacks the
   location marker, resolving is still required for the ruleset's thread-resolution rule but does
   not register a dismissal; for a markerless PR-Piet finding, request a fresh `/review` and
   answer its new marker-bearing thread as described above.

**Large-diff PR-Piet fallback (PR #406).** The default tier-1 PR-Piet run
(`deepseek/deepseek-v4.1-flash-1214`, reasoning effort max, 131072 output cap) can fail repeatedly
on a very large diff with empty/truncated output — five failed runs at ~173k tokens
(`EmptyTruncatedResponseError: finish_reason 'length' but no content received`, then
`FallbackEligibleError: model response did not contain a non-empty review mapping`), posting no
review. The reusable PR-Piet workflow's parser `scripts/parse_review_command.py` supports
`/review=<model>` gated by `config/models.allowed.yaml`; posting exactly
`/review=deepseek/deepseek-v4.1-flash` produced a completed review on the same head (`COMMENTED`
23:04:09Z). A failed run is never a review and workflows are never edited to bypass review; the
allowlisted model override is the supported fallback when the default keeps failing on a large
diff.

Then one coherent batch per PR:

```bash
# pytest.ini registers the `gpu`/`integration` markers but does not exclude them, and
# tests/gpu calls the live backend and ComfyUI (POSTs included). Exclude both here;
# GPU/integration runs belong to the dedicated runner.
"$PRD/.venv/bin/python" -m pytest tests/ -x -q \
    --ignore=tests/gpu --ignore=tests/manual -m "not gpu and not integration"
ruff check src/                          # plus ruff format --check on touched files
git commit … && git push origin HEAD:<headRefName>   # branch only
gh pr comment <N> -R m0nklabs/oelala --body '/review'
```

Settling and merging follow the standard merge-readiness rules; the loop-specific merge
mechanics are in §5.2.

### 5.2 Merge mechanics

Whether a PR may be merged is decided by the standard merge-readiness rules; this file does
not repeat them. When those rules allow a merge, verify and merge on the current base:

```bash
git fetch origin --prune || { echo "BLOCKED: fetch failed" >&2; exit 1; }
gh pr view <N> -R m0nklabs/oelala --json mergeStateStatus,mergeable,reviewDecision
gh api repos/m0nklabs/oelala/commits/<headSHA>/check-runs \
    --jq '[.check_runs[]|select(.name|test("Backend|Pre-commit|Frontend"))]|map(.conclusion)'

# 1. Would it still merge cleanly into today's main? Ask git, not a pipe:
#    `merge-tree --write-tree` writes a tree *and* exits 1 on a conflict, so
#    piping it through `head` reports success for exactly the case that matters.
if git merge-tree --write-tree origin/main origin/<headRefName> >/dev/null; then
    echo "merge is clean"
else
    echo "CONFLICT — refresh the base; that push is new work, so the window restarts"
fi

# 2. Test the RESULT of the merge, not the branch. A conflict-free merge can still
#    break when main changed an interface this branch still calls. A throwaway
#    worktree gives the combined tree without touching the branch or pushing.
WT=$(mktemp -d)
# Clean up on every exit path, so an abort never leaves a worktree behind.
trap 'git worktree remove --force "$WT" 2>/dev/null' EXIT
git worktree add -q "$WT" origin/<headRefName>
# Stop here on a failed merge or a failed test: the cleanup must not turn a red
# suite into a green-looking step, and the merge command below must not run.
( cd "$WT" && git merge -q --no-edit origin/main && \
  "$PRD/.venv/bin/python" -m pytest tests/ -x -q \
      --ignore=tests/gpu --ignore=tests/manual -m "not gpu and not integration" ) || {
    echo "❌ the merged tree does not pass — do NOT merge"; exit 1; }
#    A part of the tree with its own suite needs the same check there. For
#    src/frontend, run the vitest suite on the merged tree too. A throwaway
#    worktree has no node_modules (gitignored), so link the loop worktree's
#    install (ln -s) or run npm ci first: a missing install makes the test
#    command vacuous, and a vacuous check counts as RED, not green — learned
#    2026-11-19 when a merge aborted on an empty vitest run instead of a red one.
trap - EXIT; git worktree remove --force "$WT"

# --match-head-commit binds the merge to the commit that was just verified: without it a
# commit pushed between verification and merge would be merged on the strength of checks
# and a review that never saw it.
gh pr merge <N> -R m0nklabs/oelala --merge --delete-branch=false \
    --match-head-commit "<headSHA>"
```

Loop-specific merge practice:

- Merge oldest PR first; each PR gets its own verification above. A pass may land more than one.
- The PR-owning subagent runs the merged-tree verification above and reports the result; the
  lead confirms it as final verification before the window and the merge.
- Record the anchor in the merge comment: the merge time and the answered-review link (or the
  auto-merge result with its re-verification).
- A completed `COMMENTED` PR-Piet review on the current head with every finding handled (fixed, or
  evidence-backed reply in the inline thread and the thread resolved from `m0nk111`) and 0 open
  threads is merge-ready — `APPROVED` is not required. PR #406 merged that way (head `17d1168a`,
  0 blocking, 1 non-blocking refuted with repo evidence and resolved, 15 checks passing), with the
  15-minute window anchored at the last finding answer / check completion (23:05:05Z → 23:20:05Z;
  merged 23:20:32Z → `bc7821e`). The merge gate must accept that state, not match only `APPROVED`.
- Refresh the base with a merge commit **only when the dry run conflicts**; that push is new
  work, so the window restarts and a later run merges.
- Never use `--admin` or `--auto`: a refused merge is a finding to report, not a gate to bypass.
- If a merge fails verification or the run cannot give the PR the attention above, leave it for
  the next run and say so in the report.

### 5.3 Deploy after merge

A §5.2-qualified pull request that touches no human-gated area is merged by the loop directly:
never ask the operator whether to merge — the rules decide, and the loop acts. A pull request
that touches a human-gated area is not auto-merged: it needs the operator's approval before
merge and deploy. Merging is not the end of the pass: once `origin/main` CI is green on the head
commit being deployed after the merge, deploy merged main as the normal flow. If main CI was
still running when the previous run ended, deploy the pending merged main at the start of the
next run before any new merge:

```bash
set -euo pipefail
git -C "$HOME/oelala-hq/oelala-prd" fetch origin
MAIN=$(git -C "$HOME/oelala-hq/oelala-prd" rev-parse origin/main)
# CI gate: the fetched origin/main head must have green check runs before any pull.
# Fails closed: a non-zero gh exit, an empty check-run set (CI never ran), or any listed
# check (pending, failed or any other non-success conclusion; completed skipped/neutral
# checks are allowed) stops the deploy. --paginate inspects every page of check runs.
if ! gate=$(gh api --paginate "repos/m0nklabs/oelala/commits/$MAIN/check-runs" \
  --jq 'if .total_count == 0 then "no check runs for commit" else (.check_runs[] | select(.status != "completed" or (.conclusion != "success" and .conclusion != "skipped" and .conclusion != "neutral")) | "\(.name): \(.status)/\(.conclusion // "pending")") end'); then
  echo "CI gate could not read check runs for $MAIN; not deploying." >&2
  exit 1
fi
if [ -n "$gate" ]; then
  printf '%s\n' "$gate"
  echo "CI is not green on $MAIN; not deploying." >&2
  exit 1
fi
# merge the checked SHA itself, not the mutable origin/main ref
git -C "$HOME/oelala-hq/oelala-prd" merge --ff-only "$MAIN"
# when frontend sources changed:
(cd "$HOME/oelala-hq/oelala-prd/src/frontend" && npm run build)
# when runtime code changed (with the §4 XDG_RUNTIME_DIR exported):
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
systemctl --user restart oelala-backend oelala-frontend
# bounded readiness wait: up to 30 probes, 1 s apart, 5 s per request
for _ in $(seq 1 30); do
  curl -fsS --max-time 5 https://api.oelala.xyz/health >/dev/null && break
  sleep 1
done
curl -fsS --max-time 5 https://api.oelala.xyz/health    # version, degraded
# multi-argument is-active exits 0 when ANY unit is active; check each unit separately
for unit in oelala-backend oelala-frontend oelala-storage; do
  systemctl --user is-active "$unit"
done
```

- The CI gate sits between the fetch and the pull in the block above: the fetched `origin/main`
  head commit (not an earlier merge commit — main can advance before the deploy) must have green
  check runs on every page (`--paginate`, so a failing run past the first page is still seen).
  The gate streams one line per non-green check (pending, failed or any other non-success
  conclusion; completed `skipped`/`neutral` checks are allowed) and fails closed: non-empty
  output, a commit with no registered check runs (`total_count: 0`, e.g. just after a merge or
  when Actions has not created its runs), or a non-zero `gh` exit (rate limit, bad `$MAIN`,
  network error) stops the deploy before the pull, build or restart. If it is red, report it and
  do not deploy. If CI is still running when the run ends, report the deploy as pending and
  deploy the merged main at the start of the next run before any new merge.
- The block starts with `set -euo pipefail`, so a failed fetch, pull, build, restart or final
  health probe exits the block non-zero instead of being masked by later commands exiting 0;
  the `if ! gate=$(...)` condition and the `curl -fsS ... && break` readiness probe stay exempt
  from errexit by shell semantics.
- The pull merges the checked `$MAIN` SHA directly (`merge --ff-only "$MAIN"`), not the mutable
  `origin/main` ref, so a fetch in the shared deploy clone between the gate and the merge cannot
  slip a commit with unevaluated check runs into the deploy.
- The final status check runs `systemctl --user is-active "$unit"` once per unit in a loop: the
  multi-argument form exits 0 when any one unit is active, while the per-unit loop with
  `set -e` stops the block when any of `oelala-backend`, `oelala-frontend` or `oelala-storage`
  is inactive.
- Rebuild the frontend when frontend sources changed; restart `oelala-backend` and
  `oelala-frontend` when runtime code changed. Restart only those units — never restart
  unrelated units (`comfyui`, `minio`, `dsh-*`, `frigate`).
- Verify https://api.oelala.xyz/health (version and `degraded`), the service states and the
  served frontend bundle after the bounded readiness wait above (30 probes, 1 s apart, 5 s per
  request). If the ff-only pull, the build, a restart or any verification fails, stop, report it
  as blocked with the failing command and output, and leave recovery to the operator.
- Document every merge and deploy on tracking issue #210 and in the Agent Activity Log (AAL).
- Worker-image rebuilds (RunPod Docker images) and unusual restarts stay outside the loop, with
  the operator. Human-gated areas stay human-gated: auth changes, migrations, secrets and
  dependency majors need the operator before merge/deploy.

## 6. Phase 2 — Open issues, then pipeline seeding

```bash
# Complete records, not the newest 30 — a triage over a truncated backlog silently skips the issues
# that have waited longest, which are the ones most likely to be stale or already fixed.
gh api --paginate "repos/m0nklabs/oelala/issues?state=open&sort=created&direction=asc&per_page=100" \
  --jq '.[] | select(.pull_request == null) | "\(.number)\t\(.created_at[0:10])\t\(.user.login // "ghost")\t\([.labels[].name]|join(","))\t\(.title)"' \
  | sort -n
```

- Triage: does it still reproduce? Is it already covered by a PR or a commit on
  `origin/main`? Stale/refuted → say so on the issue with evidence and **close it**
  (`completed` when the work landed or the issue is obsolete; `not planned` when the finding is
  refuted or no longer reproducible). Leave it open when it still reproduces, needs a decision,
  or is covered only by an unmerged PR.
- **Order executable issues** (not already in a PR) by priority label: `priority:critical` >
  `priority:high` > `priority:medium` > `priority:low` > unlabeled. Within a tier,
  operator-fresh or operator-mentioned issues come first (opened or commented on by the
  operator, or named in the operator's direction for the run), then the existing preference
  below. The operator account is `m0nk111`: the opener is the survey query's `.user.login`
  column; for an issue you are ranking, check its comments for that login with
  `gh api --paginate "repos/m0nklabs/oelala/issues/<N>/comments?per_page=100" --jq '.[] | select(.user.login == "m0nk111") | "\(.created_at) \(.body[0:80])"'`
  — any result marks it operator-commented. An issue carrying several priority labels takes its
  highest.
- **Delegate instead of implementing inline.** Spawn a parallel subagent swarm — up to five
  subagents in one block, sized to the remaining open-PR headroom (§3) — for the highest-value
  executable issues, one issue per subagent.
  Each receives a standalone brief (task, scope/file ownership, constraints, definition of done,
  return format) and works in its own worktree/branch (`feat/<slug>-<issue>` or
  `fix/<slug>-<issue>` off `origin/main`), adds tests that pin the changed contract, opens its
  own PR (`Closes #N`), posts `/review` after its last commit and reports back.
- While the swarm works, the lead continues triage, coordination, final verification and merge
  preparation (§5), and PR-owning subagents keep working the open PRs on their owned branches
  (review-finding remediation, review watching, merged-tree verification). The lead collects the
  subagents' PRs and verifies their evidence itself. If a subagent's result is weak or unverified,
  the lead fixes or rejects it and says so in the report — never accept a delegate's claims
  unverified.

**Triage is mandatory every run, even when the pull-request queue is full.** The §4.1 table goes
into the report; "no executable issue" is a verdict that needs a reason per issue, not a sentence.
The failure this rule exists to prevent is recent and real: between 2026-11-19 and 2026-12-03 every
run reported "no new implementation — the PR queue is the queue", ten issues sat untouched, and one
of them (#226) turned out to be a four-line fix.

Within the priority ordering, prefer the issue that is (a) a hard rule violation, (b) blocks
another issue, or (c) has a testable contract. Never open an issue implementation in the same
files as an open pull request's pending findings — skip that issue in this run (do not hand it
to a subagent) until the PR merges — or in the same files as another subagent in the current
swarm (keep the swarm's file ownership disjoint); the swarm works the other executable issues
meanwhile.

**If no open PR or executable issue exists**, seed the pipeline from the unmerged
remote branches (state 2026-10-25, ahead/behind vs `origin/main`):

| Branch | Δ vs main | Last commit |
|---|---|---|
| `fix/prompt-gen-timeout-fallback` | +1 / −43 | 2026-09-24 |
| `feat/prompt-generator-h3-skill` | +1 / −46 | 2026-09-24 |
| `chore/remove-hardcoded-ips` | +1 / −74 | 2026-08-24 |
| `copilot/add-video-upscaling-api` | +5 / −398 | 2026-03-01 |
| `ecc-tools/oelala-1787504296949` | +12 / −112 | 2026-08-23 |
| `copilot/unified-generation-core-adapter-architecture` | +15 / −191 | 2026-04-16 |
| `feat/compute-backend-inventory` | +0 / −78 | 2026-08-23 |
| `feat/compute-node-types` | +0 / −74 | 2026-08-24 |
| `feat/minimax-h3-lora` | +0 / −69 | 2026-08-24 |
| `feat/minimax-h3-lora-cloud` | +0 / −57 | 2026-09-23 |

Per branch, oldest first, decide with evidence and report the decision:

- **still wanted** → rebase onto `origin/main` and push the result to a **new** branch
  (e.g. `revive/<slug>`) — never force-push the existing remote branch — then verify and open
  one PR (`Closes #<issue>`, creating the issue first when none exists);
- **already superseded** (its change is on `main` in another form, or the model/feature
  was retired — e.g. Wan 2.2 retired 2026-10-01) → report it as superseded with the
  commit or doc that proves it, and recommend deletion to the operator. Do not delete.
- **conflicting or unclear** → fail closed: report with the diff summary.

`+0` branches are already contained in `origin/main` — verify with
`git log origin/main --oneline --grep`/`git cherry` before calling them dead.

## 7. Phase 3 — Advance the roadmap (only if budget remains)

Pick the next step from `docs/ROADMAP.md` (and `docs/TODO_LIST.md` for concrete
leftovers), write a falsifiable issue (problem statement, acceptance criteria,
evidence links), then implement it in the same run — **one step maximum**.

## 8. Phase 4 — Report

Post one comment on the tracking issue **#210** in `m0nklabs/oelala`
(`gh issue comment 210 --body-file <tmp>`). The heading must carry the actual run time,
otherwise the log becomes unreadable:

```markdown
## Run <YYYY-MM-DD HH:MM> UTC
- window: <start> → <end> UTC
- survey: <base SHA> · <open PRs> · <open issues> · <CI> · <services> — one line
- queue: 1) <the most valuable next thing> 2) … 3) … (unchanged for three runs is itself a finding)
- PRs: #<n> <one line: what changed / settled / blocked> (or "none open")
- swarm: <subagents spawned → issue PRs and PR-owning branches, verdict: verified / lead-fixed / rejected>
- issues: every open issue gets a verdict line — actionable / needs a decision / blocked by #N /
  covered by PR #N / done with an evidence link
- pipeline: <branch decisions from §6, or "not needed">
- evidence: <commit SHAs, PR links, test counts, CI state>
- next intended action: <one line>
- blockers / operator decisions needed: <one line or "none">
- deploy: <merged PR(s) + §5.3 deploy result (ff-only pull, frontend rebuild, service restarts,
  health/service/bundle verification), or "none this run" / "blocked: main CI red" /
  "blocked: <failed deploy step>" / "pending: main CI running">
- operator follow-ups: <worker-image rebuilds, unusual restarts or other work left to the operator, or "none">
```

Report facts, not intentions: failed or unrun checks are named as such.

## 9. Failure handling

- Uncertain finding or unclear intent → fail closed: leave it for the human with evidence.
- Red CI caused by the loop's own push → fix it in the same run when in scope; otherwise
  report it. Never "fix" a gate by weakening tests.
- Red CI or failing tests that predate the run → report; do not expand scope.
- GitHub, the runner pool or the worktree unavailable → report blocked, make no changes.
- A run that produces nothing is a valid outcome: say so plainly.

## 10. Scheduling (one-time setup, done by the operator's session)

The reminder is a durable DSH Schedule task bound to the loop Session. Resolve the live task
(title `Oelala loop — development run`) with `schedule_list` for its cadence, next run and
prompt; the reminder triggers the run and this file holds its procedure. The reminder prompt must
load the procedure from `origin/main` first (`git fetch origin` then
`git show origin/main:docs/OELALA_LOOP.md`); if the live prompt still points at a worktree copy,
update the schedule task. Verify with
`schedule_list`, then prove delivery once
with a short `after_seconds` test reminder before trusting a new schedule. The Host restores a
cold Session when delivery is due, so the loop survives restarts and missed runs.

Mechanics behind the guarantee: the `dsh-web-next.service` unit for this DSH home runs
persistently and owns the scheduler; `@deepseek-ai/dsh-schedule` resolves the bound
session with `sessionController.resolveAgent(task.sessionId)` when a task is due, and a
recurring task that missed several slots delivers only its latest missed occurrence — it
does not catch up on all of them. If that unit is down at a slot the run is missed for good:
check `systemctl --user is-active dsh-web-next` when runs look silent.

The guardian loop keeps its own schedule and procedure; this document does not govern it.

The procedure is read from `origin/main` (`git fetch origin` then
`git show origin/main:docs/OELALA_LOOP.md`), and **only** from permitted sources:

1. `git show origin/main:docs/OELALA_LOOP.md` — the merged copy on `origin`;
2. `git show origin/docs/oelala-loop-procedure:docs/OELALA_LOOP.md` — this branch on `origin`
   while the PR is still open (fallback only when `origin/main` lacks the file).

The `$HOME/oelala-loop` worktree may lag and its copy is never authoritative when it differs:
refresh the worktree or ignore its copy. The operator clone `$HOME/oelala` is never consulted.
If neither source resolves, report blocked (§9).
