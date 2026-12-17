### Fixed

- The changelog check required a fragment on every pull request, including dependabot's. A
  dependency bump has no user-facing change to describe — dependabot's own PR body carries the
  release notes — so the check went red on every bump and stayed red: five pull requests were sitting
  with a failing check that nobody could satisfy without hand-writing "bump X" fragments.
  The fragment step is now skipped when the actor is `dependabot[bot]`, keyed on the actor rather
  than on the files touched, so a hand-written dependency change still needs its fragment.
