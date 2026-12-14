### Fixed

- **The changelog exemption stopped applying when the check was re-run.** It keyed on
  `github.actor`, which names whoever triggered *that run* rather than the pull request's author: a
  re-run, or a human merging `main` into a dependabot branch, flipped the actor and the check failed
  again. Three dependabot pull requests (#267, #268, #270) sat `BLOCKED` behind a check that had been
  failing since 2026-11-23 for exactly this reason. It keys on the pull request's author now.
