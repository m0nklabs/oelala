### Changed

- **`.github/CODEOWNERS` removed.** The code-owner gate it powered no longer applies. Because the
  file matches on paths, the dependency-manifest entries also required a human review for every
  minor and patch bump; that obstruction is why the operator asked for its removal.
- **Fifteen workflows that had stopped being used are removed:** the Copilot coding-agent
  automation (`auto-apply-copilot-review`, `auto-approve-workflows`, `copilot-auto-assign`,
  `copilot-auto-assign-simple`, `copilot-auto-review-llm`, `copilot-branch-ci`,
  `copilot-ci-feedback`, `copilot-escalate`, `copilot-ready-pr`, `copilot-rebase`,
  `copilot-review-feedback`, `custom-agent`), the broken `dependabot-automerge` (the repository
  does not allow auto-merge, so every run that got that far failed with `Auto merge is not allowed
  for this repository`), the never-used `release.yml` (it also still carried another project's
  links) and `run-db-migration.yml` (it applied one fixed historical migration).
- **`.github/COPILOT_WORKFLOW.md` removed** with the automation it described; the reference to it
  in `AGENTS.md` is updated and the synced copies (`CLAUDE.md`, `.goosehints`) were rebuilt.
