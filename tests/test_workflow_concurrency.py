"""Contract tests for PR workflow concurrency groups (issue #407).

The shared m0nklabs org runner pool has four runners. Every push to a PR branch
re-triggers each PR workflow; without a concurrency group the superseded runs
stay queued and starve the pool for the whole org. These tests pin the contract
for every workflow that runs on pull_request or pull_request_review:

* a concurrency group keyed on the ref, so each PR branch is its own group
* superseded PR runs are cancelled, but only for pull_request events
* non-PR events get a per-run group: GitHub replaces an existing pending run in
  the same concurrency group even when cancel-in-progress is false
"""

from pathlib import Path

import yaml


WORKFLOWS_DIR = Path(__file__).resolve().parents[1] / ".github" / "workflows"

# Issue #407 explicitly leaves GPU Integration Tests out of this change: it is
# serialized by the GPU lock and is also callable via workflow_call.
EXCLUDED_WORKFLOWS = {"gpu-tests.yml"}

# Triggers whose runs must never be cancelled by a newer event.
NON_PR_RUN_TRIGGERS = {"push", "schedule", "workflow_dispatch", "pull_request_review"}

PR_ONLY_CANCEL = "${{github.event_name=='pull_request'}}"

# Non-PR runs get a unique group per run so a newer run cannot replace a pending one.
RUN_UNIQUE_GROUP = "${{github.event_name=='pull_request'&&'pr'||github.run_id}}"


def _load_workflows() -> dict[str, dict]:
    return {
        path.name: yaml.safe_load(path.read_text(encoding="utf-8"))
        for path in sorted(WORKFLOWS_DIR.glob("*.y*ml"))
    }


def _triggers(workflow: dict) -> set[str]:
    # PyYAML (YAML 1.1) parses the bare `on` key as the boolean True.
    on = workflow.get("on", workflow.get(True))
    if isinstance(on, str):
        return {on}
    if isinstance(on, (dict, list)):
        return set(on)
    return set()


def _has_pr_trigger(workflow: dict) -> bool:
    return bool(_triggers(workflow) & {"pull_request", "pull_request_review"})


def _pr_workflows() -> dict[str, dict]:
    return {
        name: workflow
        for name, workflow in _load_workflows().items()
        if name not in EXCLUDED_WORKFLOWS and _has_pr_trigger(workflow)
    }


def test_pr_workflows_have_concurrency_group_keyed_on_ref():
    for name, workflow in _pr_workflows().items():
        concurrency = workflow.get("concurrency")
        assert isinstance(concurrency, dict), f"{name}: missing concurrency block"
        group = concurrency.get("group")
        # The issue allows either a ref-keyed group or a PR-number-keyed one
        # (pr-piet.yml predates this change and keys on the PR/issue number).
        keyed = isinstance(group, str) and (
            "github.ref" in group or "github.event.pull_request.number" in group
        )
        message = f"{name}: concurrency.group must be keyed on github.ref or the PR number, got {group!r}"
        assert keyed, message
        # Concurrency groups are repository-wide, so each workflow needs its own
        # namespace; legacy pr-piet.yml already prefixes its group with "pr-piet-".
        namespaced = "github.workflow" in group or name == "pr-piet.yml"
        message = (
            f"{name}: concurrency.group must be namespaced per workflow, got {group!r}"
        )
        assert namespaced, message


def test_multi_trigger_pr_workflows_distinguish_event_name_in_group():
    for name, workflow in _pr_workflows().items():
        triggers = _triggers(workflow)
        if len(triggers) <= 1:
            continue
        group = workflow["concurrency"]["group"]
        message = f"{name}: concurrency.group must distinguish {sorted(triggers)} via github.event_name"
        assert "github.event_name" in group, message


def test_cancel_in_progress_is_limited_to_pull_request_events():
    for name, workflow in _pr_workflows().items():
        triggers = _triggers(workflow)
        cancel = workflow["concurrency"].get("cancel-in-progress")
        if not triggers & NON_PR_RUN_TRIGGERS:
            # PR-only workflows must still cancel superseded PR runs.
            assert cancel is True or (
                isinstance(cancel, str) and "".join(cancel.split()) == PR_ONLY_CANCEL
            ), f"{name}: superseded PR runs must be cancelled, got {cancel!r}"
            continue
        message = f"{name}: cancel-in-progress must not cancel main/schedule runs"
        assert cancel is not True, message
        message = f"{name}: cancel-in-progress must be an expression"
        assert isinstance(cancel, str), message
        normalized = "".join(cancel.split())
        message = f"{name}: cancel-in-progress must be true only for pull_request, got {cancel!r}"
        assert normalized == PR_ONLY_CANCEL, message


def test_non_pr_runs_get_a_unique_concurrency_group():
    """GitHub replaces a pending run when another run joins the same group, even with
    cancel-in-progress false, so push/schedule/dispatch/review events need a per-run group.

    pull_request runs must keep sharing the ref group so a push cancels the superseded run.
    """
    for name, workflow in _pr_workflows().items():
        triggers = _triggers(workflow)
        if not triggers & NON_PR_RUN_TRIGGERS:
            continue
        group = workflow["concurrency"]["group"]
        normalized = "".join(group.split())
        message = f"{name}: non-PR runs must be unique per run, got {group!r}"
        assert RUN_UNIQUE_GROUP in normalized, message
        message = (
            f"{name}: pull_request runs must still share the ref group, got {group!r}"
        )
        assert "github.event_name=='pull_request'" in normalized, message


def test_covered_and_excluded_workflows_exist():
    # Guard against a path typo turning the contract tests vacuous.
    workflows = _load_workflows()
    assert "gpu-tests.yml" in workflows
    assert _has_pr_trigger(workflows["gpu-tests.yml"])
    assert len(_pr_workflows()) >= 6
    # `github.workflow` is the workflow's `name:` (or the file path when unset);
    # duplicate names would let PR runs of different workflows cancel each other.
    names = [
        workflow.get("name", name)
        for name, workflow in _pr_workflows().items()
        if "github.workflow" in workflow["concurrency"].get("group", "")
    ]
    assert len(names) == len(set(names)), f"duplicate workflow names: {names}"
