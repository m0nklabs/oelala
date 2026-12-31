"""The model-usage report has to be right about two things or it is dangerous.

It decides which weights are candidates for deletion, so (a) it must count code references, not
only workflows — a 12 GB model referenced solely by an adapter looked unreferenced until it did —
and (b) it must not count symlinked weights as reclaimable bytes, because deleting a link frees
nothing. Both were real bugs during development; these tests pin them.
"""

import errno
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS_DIR = Path(__file__).parent.parent / "scripts"
SCRIPT = SCRIPTS_DIR / "report_model_usage.py"
sys.path.insert(0, str(SCRIPTS_DIR))

import report_model_usage as report  # noqa: E402


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def _allocated(path: Path) -> int:
    """Allocated disk bytes, matching the report's st_blocks basis (logical fallback elsewhere)."""
    st = os.stat(path)
    return st.st_blocks * 512 if hasattr(st, "st_blocks") else st.st_size


def _count_script_stats(target: Path, monkeypatch):
    """A getter counting ``Path.stat`` calls on *target* issued by the report script itself.

    CPython 3.12's ``Path.resolve()`` calls ``p.stat()`` internally while 3.14 does not, so
    counting raw ``Path.stat`` hits depends on the interpreter; restricting the count to frames
    inside ``report_model_usage.py`` measures only the script's own sizing stats. Both paths are
    compared canonically: a tmp_path reached through a symlink (macOS ``/var``) is statted by
    its resolved name, which would never equal the unresolved ``target`` argument.
    """
    calls = 0
    real_stat = Path.stat
    script = os.path.realpath(report.__file__)
    resolved_target = os.path.realpath(target)

    def counting_stat(self, *args, **kwargs):
        nonlocal calls
        caller = sys._getframe(1).f_code.co_filename
        if os.path.realpath(self) == resolved_target and os.path.realpath(caller) == script:
            calls += 1
        return real_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", counting_stat)
    return lambda: calls


def test_a_known_filename_is_found_in_any_file_type(tmp_path):
    """The real path: known filenames are substring-tested against the file text."""
    candidates = {"wan_q6.gguf", "krea2_turbo_int8_convrot.safetensors"}
    _write(tmp_path / "wf.json", '{"1": {"inputs": {"ckpt_name": "wan_q6.gguf"}}}')
    _write(tmp_path / "adapter.py", 'MODEL = "krea2_turbo_int8_convrot.safetensors"')

    assert (
        report.collect_references(tmp_path, ("*.json", "*.py"), candidates)
        == candidates
    )


def test_filenames_with_spaces_are_recovered(tmp_path):
    """A whitespace split turned "wan 2.2.safetensors" into "2.2.safetensors".

    The real file then matched nothing and landed in "referenced nowhere" — the
    dangerous direction, because that bucket is the prune list.
    """
    _write(tmp_path / "wf.json", '{"ckpt_name": "wan 2.2.safetensors"}')

    models = tmp_path / "models"
    _write(models / "wan 2.2.safetensors", "x" * 5)
    candidates = {"wan 2.2.safetensors"}
    result = report.classify(
        [models], report.collect_references(tmp_path, ("*.json",), candidates), set()
    )
    assert [Path(e["path"]).name for e in result["by_workflow"]] == [
        "wan 2.2.safetensors"
    ]
    assert result["unreferenced"] == []


def test_an_apostrophe_before_the_filename_does_not_hide_it(tmp_path):
    """A minified workflow can hold a prompt like "a person's hat" on the same line.

    Quote-pairing tokenisation shifted on that apostrophe and pushed a live space-named weight
    onto the prune list; a substring match has no pairing to shift.
    """
    _write(
        tmp_path / "wf.json",
        '{"prompt": "a person\'s hat", "ckpt_name": "wan 2.2.safetensors"}',
    )
    found = report.collect_references(tmp_path, ("*.json",), {"wan 2.2.safetensors"})
    assert found == {"wan 2.2.safetensors"}


def test_workflow_paths_still_match_a_known_filename(tmp_path):
    """Workflows store paths, not bare names; a substring test still finds the file."""
    _write(tmp_path / "wf.json", '"models/diffusion_models/krea2_turbo.safetensors"')
    found = report.collect_references(
        tmp_path, ("*.json",), {"krea2_turbo.safetensors"}
    )
    assert found == {"krea2_turbo.safetensors"}


def test_collect_references_walks_nested_roots(tmp_path):
    _write(tmp_path / "a" / "b" / "deep.json", '"x.safetensors"')
    assert report.collect_references(tmp_path, ("*.json",)) == {"x.safetensors"}


def test_missing_root_is_not_an_error(tmp_path):
    assert report.collect_references(tmp_path / "nope", ("*.json",)) == set()


def test_classify_separates_workflow_code_and_unreferenced(tmp_path):
    models = tmp_path / "models"
    for name in ("by_workflow.safetensors", "by_code.gguf", "orphan.ckpt"):
        _write(models / name, "x" * 10)

    result = report.classify([models], {"by_workflow.safetensors"}, {"by_code.gguf"})

    assert [Path(e["path"]).name for e in result["by_workflow"]] == [
        "by_workflow.safetensors"
    ]
    assert [Path(e["path"]).name for e in result["by_code"]] == ["by_code.gguf"]
    assert [Path(e["path"]).name for e in result["unreferenced"]] == ["orphan.ckpt"]
    assert result["bytes"]["none"] == _allocated(models / "orphan.ckpt")
    assert result["logical_bytes"]["none"] == 10


def test_symlinked_weights_are_reported_but_count_zero_bytes(tmp_path):
    """The bug this pins: following symlinks claimed 36 GB that lived on another mount."""
    real = _write(tmp_path / "elsewhere" / "big.safetensors", "x" * 100)
    models = tmp_path / "models"
    models.mkdir()
    (models / "big.safetensors").symlink_to(real)
    _write(models / "local.safetensors", "x" * 7)

    result = report.classify([models], set(), set())

    assert [Path(e["path"]).name for e in result["symlinked"]] == ["big.safetensors"]
    assert result["symlinked"][0]["target"] == str(real)
    assert result["total_bytes"] == _allocated(models / "local.safetensors"), (
        "only the real file may count toward reclaim"
    )


def test_a_single_weight_file_can_be_a_root(tmp_path):
    """Otherwise `--models-root some/model.safetensors` reports "0 bytes", i.e. nothing to prune."""
    one = tmp_path / "one.safetensors"
    _write(one, "x" * 12)

    result = report.classify([one], set(), set())

    assert result["unreferenced"], result
    assert Path(result["unreferenced"][0]["path"]).name == "one.safetensors"
    assert result["unreferenced"][0]["size"] == 12


def test_cli_json_output_is_machine_readable(tmp_path):
    models = tmp_path / "models"
    _write(models / "orphan.ckpt", "x" * 4)
    workflows = tmp_path / "workflows"
    _write(workflows / "wf.json", '"nothing.safetensors"')

    completed = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "report_model_usage.py"),
            "--models-root",
            str(models),
            "--workflows-root",
            str(workflows),
            "--code-root",
            str(tmp_path),  # no code references
            "--registry",
            str(tmp_path / "none"),
            "--json",
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stderr
    payload = json.loads(completed.stdout)
    assert payload["bytes"]["none"] == _allocated(models / "orphan.ckpt")
    assert [Path(e["path"]).name for e in payload["unreferenced"]] == ["orphan.ckpt"]


def test_missing_explicit_root_warns_on_stderr(tmp_path):
    """A typo in --code-root would under-count references; say so instead of shrugging."""
    models = tmp_path / "models"
    _write(models / "maybe.ckpt", "x" * 3)
    workflows = tmp_path / "workflows"
    workflows.mkdir()

    completed = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "report_model_usage.py"),
            "--models-root",
            str(models),
            "--workflows-root",
            str(workflows),
            "--code-root",
            str(tmp_path / "typo-does-not-exist"),
            "--registry",
            str(tmp_path / "none"),
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert completed.returncode == 0
    assert "does not exist" in completed.stderr
    assert "more weights will look unreferenced" in completed.stderr


def test_missing_models_root_warns_without_the_reference_tail(tmp_path):
    """A missing models root yields an empty weight report, not more unreferenced references."""
    workflows = tmp_path / "workflows"
    workflows.mkdir()
    code = tmp_path / "code"
    code.mkdir()
    registry = tmp_path / "registry"
    registry.mkdir()

    completed = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "report_model_usage.py"),
            "--models-root",
            str(tmp_path / "missing-models"),
            "--workflows-root",
            str(workflows),
            "--code-root",
            str(code),
            "--registry",
            str(registry),
            "--json",
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert completed.returncode == 0, completed.stderr
    assert "missing-models" in completed.stderr
    assert "does not exist" in completed.stderr
    assert "more weights will look unreferenced" not in completed.stderr
    assert "no regular weights under it are counted" in completed.stderr


@pytest.mark.parametrize("flag", ["--help"])
def test_help_runs(flag):
    completed = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "report_model_usage.py"), flag],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode == 0
    assert "--models-root" in completed.stdout


def test_a_single_file_can_be_a_root(tmp_path):
    """`--registry` accepts a file, so `--workflows-root` must too, or the set silently empties."""
    wf = _write(tmp_path / "one-workflow.json", '{"ckpt_name": "wan 2.2.safetensors"}')
    found = report.collect_references(wf, ("*.json",), {"wan 2.2.safetensors"})
    assert found == {"wan 2.2.safetensors"}


def test_a_vanishing_weight_file_does_not_abort_the_walk(tmp_path, monkeypatch):
    """A weight removed between the walk and _describe_weight's lstat() must not abort the walk."""
    models = tmp_path / "models"
    _write(models / "vanishing.safetensors", "x" * 4)
    _write(models / "stays.safetensors", "x" * 6)

    real_lstat = Path.lstat

    def flaky_lstat(self, *args, **kwargs):
        if self.name == "vanishing.safetensors":
            raise FileNotFoundError(errno.ENOENT, "gone", str(self))
        return real_lstat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "lstat", flaky_lstat)

    result = report.classify([models], set(), set())

    assert [Path(e["path"]).name for e in result["unreferenced"]] == [
        "stays.safetensors"
    ]


def test_a_dangling_weight_symlink_is_reported_as_a_symlink(tmp_path):
    """is_file() follows the link, so a broken one would vanish from the report entirely."""
    models = tmp_path / "models"
    models.mkdir()
    (models / "broken.safetensors").symlink_to(tmp_path / "does-not-exist.safetensors")
    _write(models / "real.safetensors", "x" * 7)

    result = report.classify([models], set(), set())

    assert [Path(e["path"]).name for e in result["symlinked"]] == ["broken.safetensors"]
    assert result["symlinked"][0]["size"] == 0
    assert [Path(e["path"]).name for e in result["unreferenced"]] == [
        "real.safetensors"
    ]


def test_overlapping_roots_are_not_counted_twice(tmp_path):
    """`--models-root` is repeatable; a parent plus one of its children must not double the total."""
    models = tmp_path / "models"
    _write(models / "a.safetensors", "x" * 10)
    _write(models / "sub" / "b.safetensors", "x" * 20)

    once = report.classify([models], set(), set())
    twice = report.classify([models, models / "sub"], set(), set())

    expected = _allocated(models / "a.safetensors") + _allocated(models / "sub" / "b.safetensors")
    assert once["total_bytes"] == twice["total_bytes"] == expected
    assert len(twice["unreferenced"]) == 2
    assert [entry["reclaimable"] for entry in twice["unreferenced"]] == [
        _allocated(models / "a.safetensors"),
        _allocated(models / "sub" / "b.safetensors"),
    ]
    assert all("nlink" not in entry for entry in twice["unreferenced"])


def test_a_symlinked_model_directory_is_reported_not_silently_skipped(tmp_path):
    """Production stores 36.9 GB behind symlinked directories; rglob never entered them."""
    models = tmp_path / "models"
    outside = tmp_path / "elsewhere"
    models.mkdir()
    outside.mkdir()
    _write(outside / "big.safetensors", "x" * 100)
    (models / "linked-models").symlink_to(outside)

    result = report.classify([models], set(), set())

    assert [Path(e["path"]).name for e in result["symlinked"]] == ["linked-models"]
    # The size is what is *behind* the link, reported for honesty but never counted in the total:
    # deleting the link frees none of it.
    assert result["symlinked"][0]["size"] == 100
    assert result["total_bytes"] == 0


def test_tree_size_does_not_count_a_file_symlink_beside_its_target(tmp_path):
    """A file symlink must not add its target's size a second time to the linked-tree figure."""
    tree = tmp_path / "tree"
    target = _write(tree / "target.safetensors", "x" * 64)
    (tree / "alias.safetensors").symlink_to(target)

    assert report._tree_size(tree) == 64


def test_a_linked_directory_does_not_count_links_to_scanned_weights(tmp_path):
    """A link inside a linked directory pointing at a scanned weight is not part of its size."""
    models = tmp_path / "models"
    target = _write(models / "orphan.safetensors", "x" * 50)
    elsewhere = tmp_path / "elsewhere"
    _write(elsewhere / "extra.safetensors", "y" * 30)
    (elsewhere / "used.safetensors").symlink_to(target)
    (models / "linked").symlink_to(elsewhere, target_is_directory=True)

    result = report.classify([models], set(), set())

    assert [Path(e["path"]).name for e in result["symlinked"]] == ["linked"]
    assert result["symlinked"][0]["size"] == 30
    assert result["total_bytes"] == _allocated(target)


def test_two_linked_directories_to_the_same_target_count_bytes_once(tmp_path):
    """Two symlinked entries sharing a target must not double the behind-the-links total."""
    models = tmp_path / "models"
    models.mkdir()
    shared = tmp_path / "shared"
    _write(shared / "weight.safetensors", "x" * 100)
    (models / "clip").symlink_to(shared, target_is_directory=True)
    (models / "text_encoders").symlink_to(shared, target_is_directory=True)

    result = report.classify([models], set(), set())

    assert sorted(Path(e["path"]).name for e in result["symlinked"]) == [
        "clip",
        "text_encoders",
    ]
    assert sum(e["size"] for e in result["symlinked"]) == 100
    assert result["total_bytes"] == 0


def test_a_linked_directory_and_a_file_link_into_it_count_bytes_once(tmp_path):
    """A directory symlink plus a file symlink to a file behind it must not double that file."""
    models = tmp_path / "models"
    models.mkdir()
    shared = tmp_path / "shared"
    weight = _write(shared / "weight.safetensors", "x" * 100)
    (models / "linked").symlink_to(shared, target_is_directory=True)
    (models / "alias.safetensors").symlink_to(weight)

    result = report.classify([models], set(), set())

    assert sorted(Path(e["path"]).name for e in result["symlinked"]) == [
        "alias.safetensors",
        "linked",
    ]
    assert sum(e["size"] for e in result["symlinked"]) == 100
    assert result["total_bytes"] == 0


def test_a_file_symlink_to_a_scanned_weight_claims_no_behind_link_bytes(tmp_path):
    """A symlink to a regular weight under the same root must not count those bytes twice."""
    models = tmp_path / "models"
    orphan = _write(models / "orphan.safetensors", "x" * 50)
    (models / "used.safetensors").symlink_to(orphan)

    result = report.classify([models], set(), set())

    assert [Path(e["path"]).name for e in result["symlinked"]] == ["used.safetensors"]
    assert result["symlinked"][0]["size"] == 0
    assert [Path(e["path"]).name for e in result["unreferenced"]] == [
        "orphan.safetensors"
    ]
    assert result["total_bytes"] == _allocated(orphan)


def test_a_directory_symlink_to_a_scanned_directory_claims_no_behind_link_bytes(
    tmp_path,
):
    """A symlink to a real directory inside the root must not recount its weight files."""
    models = tmp_path / "models"
    weight = _write(models / "real" / "weight.safetensors", "x" * 50)
    (models / "linked").symlink_to(models / "real", target_is_directory=True)

    result = report.classify([models], set(), set())

    assert [Path(e["path"]).name for e in result["symlinked"]] == ["linked"]
    assert result["symlinked"][0]["size"] == 0
    assert [Path(e["path"]).name for e in result["unreferenced"]] == [
        "weight.safetensors"
    ]
    assert result["total_bytes"] == _allocated(weight)


def test_a_linked_directory_counts_hardlinked_weights_once(tmp_path):
    """Hard links behind a linked dir are one inode: the behind-links figure counts it once."""
    models = tmp_path / "models"
    models.mkdir()
    elsewhere = tmp_path / "elsewhere"
    weight = _write(elsewhere / "weight.safetensors", "x" * 100)
    os.link(weight, elsewhere / "alias.safetensors")
    (models / "linked").symlink_to(elsewhere, target_is_directory=True)

    result = report.classify([models], set(), set())

    assert [Path(e["path"]).name for e in result["symlinked"]] == ["linked"]
    assert result["symlinked"][0]["size"] == 100
    assert sum(e["size"] for e in result["symlinked"]) == 100
    assert result["total_bytes"] == 0
    # Same accounting as regular classification of that directory: one inode, logical size once.
    regular = report.classify([elsewhere], set(), set())
    assert regular["total_logical_bytes"] == 100
    assert result["symlinked"][0]["size"] == regular["total_logical_bytes"]


def test_a_file_symlink_to_a_hardlink_alias_behind_a_linked_dir_adds_nothing(tmp_path):
    """The inode was already counted through the linked directory, whatever alias names it."""
    models = tmp_path / "models"
    models.mkdir()
    elsewhere = tmp_path / "elsewhere"
    weight = _write(elsewhere / "weight.safetensors", "x" * 100)
    alias = elsewhere / "alias.safetensors"
    os.link(weight, alias)
    (models / "linked").symlink_to(elsewhere, target_is_directory=True)
    (models / "alias.safetensors").symlink_to(alias)

    result = report.classify([models], set(), set())

    assert sorted(Path(e["path"]).name for e in result["symlinked"]) == [
        "alias.safetensors",
        "linked",
    ]
    assert sum(e["size"] for e in result["symlinked"]) == 100
    assert result["total_bytes"] == 0


def test_a_hardlink_to_a_scanned_weight_behind_a_linked_dir_adds_no_bytes(tmp_path):
    """Bytes already counted as regular inventory do not reappear behind the links."""
    models = tmp_path / "models"
    used = _write(models / "used.safetensors", "x" * 100)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    os.link(used, elsewhere / "alias.safetensors")
    (models / "linked").symlink_to(elsewhere, target_is_directory=True)

    result = report.classify([models], set(), set())

    assert [Path(e["path"]).name for e in result["symlinked"]] == ["linked"]
    assert result["symlinked"][0]["size"] == 0
    assert result["total_bytes"] == _allocated(used)


def test_a_file_symlink_enumerated_before_a_linked_dir_leaves_the_total_intact(
    tmp_path,
):
    """Sizing order must not zero the behind-links total: one inode, still 100 bytes once."""
    models = tmp_path / "models"
    models.mkdir()
    elsewhere = tmp_path / "elsewhere"
    weight = _write(elsewhere / "weight.safetensors", "x" * 100)
    alias = elsewhere / "alias.safetensors"
    os.link(weight, alias)
    (models / "alias.safetensors").symlink_to(alias)
    (models / "sub").mkdir()
    (models / "sub" / "linked").symlink_to(elsewhere, target_is_directory=True)

    result = report.classify([models], set(), set())

    assert sorted(Path(e["path"]).name for e in result["symlinked"]) == [
        "alias.safetensors",
        "linked",
    ]
    assert sum(e["size"] for e in result["symlinked"]) == 100
    assert result["total_bytes"] == 0


def test_zero_inode_linked_weights_fall_back_to_resolved_paths(tmp_path, monkeypatch):
    """st_ino == 0 keeps one key per resolved path, matching regular classification."""
    models = tmp_path / "models"
    models.mkdir()
    elsewhere = tmp_path / "elsewhere"
    weight = _write(elsewhere / "weight.safetensors", "x" * 100)
    _write(elsewhere / "second.safetensors", "y" * 200)
    (models / "alias.safetensors").symlink_to(weight)
    (models / "linked").symlink_to(elsewhere, target_is_directory=True)
    real_stat = Path.stat
    real_lstat = Path.lstat

    class ZeroInodeStat:
        def __init__(self, real):
            self._real = real

        def __getattr__(self, name):
            if name == "st_ino":
                return 0
            return getattr(self._real, name)

    def zero_inode_stat(self, *args, **kwargs):
        return ZeroInodeStat(real_stat(self, *args, **kwargs))

    def zero_inode_lstat(self, *args, **kwargs):
        return ZeroInodeStat(real_lstat(self, *args, **kwargs))

    monkeypatch.setattr(Path, "stat", zero_inode_stat)
    monkeypatch.setattr(Path, "lstat", zero_inode_lstat)

    result = report.classify([models], set(), set())
    regular = report.classify([elsewhere], set(), set())

    assert regular["total_logical_bytes"] == 300
    assert sum(e["size"] for e in result["symlinked"]) == 300
    assert result["total_bytes"] == 0


def test_claim_symlink_size_resolves_target_when_inode_is_zero(tmp_path, monkeypatch):
    """The no-inode fallback uses the canonical path, like _tree_size and _linked_target_size."""
    real = tmp_path / "real"
    target = _write(real / "weight.safetensors", "x" * 100)
    alias_dir = tmp_path / "alias-dir"
    alias_dir.symlink_to(real, target_is_directory=True)
    real_stat = Path.stat

    class ZeroInodeStat:
        def __init__(self, inner):
            self._inner = inner

        def __getattr__(self, name):
            if name == "st_ino":
                return 0
            return getattr(self._inner, name)

    def zero_inode_stat(self, *args, **kwargs):
        return ZeroInodeStat(real_stat(self, *args, **kwargs))

    monkeypatch.setattr(Path, "stat", zero_inode_stat)
    described = (
        tmp_path / "link.safetensors",
        100,
        0,
        True,
        str(alias_dir / target.name),
        0,
        0,
        0,
    )

    claimed = report._claim_symlink_size(described, {str(target.resolve())})

    assert claimed[1] == 0


def test_the_no_flag_invocation_resolves_the_defaults():
    """The documented primary usage must not crash: it resolves the checkout-relative seam."""
    completed = subprocess.run(
        [sys.executable, str(SCRIPT), "--top", "1"],
        capture_output=True,
        text=True,
        timeout=300,
    )

    assert completed.returncode == 0, completed.stderr[-400:]
    assert "model roots" in completed.stdout
    assert "total weight size" in completed.stdout


def test_a_symlink_cycle_does_not_hang_the_size_walk(tmp_path):
    """`followlinks=True` plus a cycle: the walk must terminate and count each file once."""
    base = tmp_path / "tree"
    (base / "a").mkdir(parents=True)
    (base / "a" / "x.safetensors").write_text("y" * 50)
    (base / "a" / "loop-back").symlink_to(base)

    assert report._tree_size(base) == 50


def test_an_escaped_unicode_filename_is_recovered(tmp_path):
    """json.dumps(ensure_ascii=True) stores 模型.safetensors as \\uXXXX; raw search misses it."""
    workflows = tmp_path / "workflows"
    workflow = _write(
        workflows / "wf.json",
        json.dumps({"nodes": [{"widgets_values": ["模型.safetensors"]}]}),
    )
    assert "\\u6a21" in workflow.read_text(), "fixture must exercise JSON escaping"

    referenced = report.collect_references(workflows, ("*.json",), {"模型.safetensors"})

    assert "模型.safetensors" in referenced


def test_text_reads_use_utf8_for_literal_unicode_references(tmp_path, monkeypatch):
    """A non-UTF-8 default locale must not hide literal unicode weight or pack names."""
    workflows = tmp_path / "workflows"
    workflows.mkdir()
    (workflows / "wf.json").write_text(
        json.dumps({"ckpt_name": "模型.safetensors"}, ensure_ascii=False),
        encoding="utf-8",
    )
    code = tmp_path / "code"
    code.mkdir()
    (code / "loader.py").write_text(
        'MODEL = "模型.safetensors"\nFaceAnalysis(name="模型")\n',
        encoding="utf-8",
    )
    read_calls = []
    real_read_text = Path.read_text

    def utf8_only_read_text(self, *args, **kwargs):
        read_calls.append(self)
        assert kwargs.get("encoding") == "utf-8", kwargs
        return real_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", utf8_only_read_text)

    assert report.collect_references(workflows, ("*.json",), {"模型.safetensors"}) == {
        "模型.safetensors"
    }
    assert report._python_model_pack_names(code) == {"模型"}
    assert {path.name for path in read_calls} == {"wf.json", "loader.py"}


def test_a_symlinked_workflow_directory_is_traversed(tmp_path):
    """rglob() does not enter a linked directory; a reference inside it must still count."""
    real = tmp_path / "real-workflows"
    _write(real / "wf.json", '{"nodes": [{"widgets_values": ["linked.safetensors"]}]}')
    workflows = tmp_path / "workflows"
    workflows.mkdir()
    (workflows / "linked").symlink_to(real, target_is_directory=True)
    (workflows / "loop").symlink_to(workflows, target_is_directory=True)

    referenced = report.collect_references(workflows, ("*.json",), {"linked.safetensors"})

    assert "linked.safetensors" in referenced


def test_a_symlinked_models_root_does_not_count_target_bytes(tmp_path):
    """A directory symlink as --models-root must not claim its target as reclaimable."""
    real = tmp_path / "real-models"
    _write(real / "big.safetensors", "x" * 4096)
    root = tmp_path / "models"
    root.symlink_to(real, target_is_directory=True)

    result = report.classify([root], set(), set())

    assert result["total_bytes"] == 0, result
    assert len(result["symlinked"]) == 1, result
    assert result["symlinked"][0]["path"] == str(root)


def test_an_unreadable_reference_directory_warns_instead_of_vanishing(
    tmp_path, monkeypatch, capsys
):
    """os.walk() skips an unreadable subdirectory silently without an onerror handler."""
    workflows = tmp_path / "workflows"
    _write(workflows / "wf.json", '{"name": "reachable.safetensors"}')
    blocked = workflows / "blocked"
    blocked.mkdir()
    error = PermissionError(13, "Permission denied", str(blocked))
    import os as _os

    real_walk = _os.walk

    def failing_walk(top, *args, **kwargs):
        onerror = kwargs.pop("onerror", None)
        for dirpath, dirnames, filenames in real_walk(top, *args, **kwargs):
            yield dirpath, dirnames, filenames
        if onerror is not None:
            onerror(error)

    monkeypatch.setattr(report.os, "walk", failing_walk)

    report.collect_references(workflows, ("*.json",), {"unreachable.safetensors"})
    captured = capsys.readouterr()

    assert "cannot traverse" in captured.err
    assert str(blocked) in captured.err


def test_an_unresolvable_reference_directory_warns_before_pruning(
    tmp_path, monkeypatch, capsys
):
    """An unresolvable directory must warn before the walk prunes it, not vanish silently."""
    workflows = tmp_path / "workflows"
    _write(workflows / "wf.json", '{"name": "reachable.safetensors"}')
    blocked = workflows / "blocked"
    _write(blocked / "deep.json", '{"name": "hidden.safetensors"}')
    real_resolve = Path.resolve

    def raising_resolve(self, *args, **kwargs):
        if self == blocked:
            raise RuntimeError(f"Symlink loop from {self}")
        return real_resolve(self, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", raising_resolve)

    referenced = report.collect_references(
        workflows, ("*.json",), {"hidden.safetensors"}
    )
    captured = capsys.readouterr()

    assert "hidden.safetensors" not in referenced
    assert "cannot resolve symlink" in captured.err
    assert str(blocked) in captured.err


@pytest.mark.parametrize("predicate", ["is_file", "is_dir"])
def test_unreadable_reference_root_predicates_warn_instead_of_crashing(
    tmp_path, monkeypatch, capsys, predicate
):
    """An unreadable reference root predicate must warn instead of aborting."""
    root = tmp_path / "refs"
    _write(root / "wf.json", '{"name": "x.safetensors"}')
    real = getattr(Path, predicate)

    def raising(self, *args, **kwargs):
        if self == root:
            raise PermissionError(13, "Permission denied", str(root))
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, predicate, raising)

    assert report.iter_texts(root, ("*.json",)) == []
    captured = capsys.readouterr()

    assert "cannot traverse" in captured.err
    assert str(root) in captured.err


@pytest.mark.parametrize("predicate", ["is_symlink", "is_file", "is_dir"])
def test_unreadable_root_predicates_warn_instead_of_crashing(
    tmp_path, monkeypatch, capsys, predicate
):
    """A root predicate raising PermissionError must warn and skip, not abort the report."""
    models = tmp_path / "models"
    _write(models / "orphan.safetensors", "x" * 8)
    real = getattr(Path, predicate)

    def raising(self, *args, **kwargs):
        if self == models:
            raise PermissionError(13, "Permission denied", str(models))
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, predicate, raising)

    result = report.classify([models], set(), set())
    captured = capsys.readouterr()

    assert result["unreferenced"] == []
    assert "cannot traverse" in captured.err
    assert str(models) in captured.err


@pytest.mark.parametrize("predicate,as_dir", [("is_dir", True), ("is_file", False)])
def test_unreadable_registry_root_warns_without_aborting(
    tmp_path, monkeypatch, capsys, predicate, as_dir
):
    """The --registry branch must catch PermissionError from root probes and continue."""
    models = tmp_path / "models"
    _write(models / "orphan.safetensors", "x" * 8)
    workflows = tmp_path / "workflows"
    workflows.mkdir()
    code = tmp_path / "code"
    code.mkdir()
    registry = tmp_path / "registry"
    if as_dir:
        registry.mkdir()
    else:
        _write(registry, "")
    real = getattr(Path, predicate)

    def raising(self, *args, **kwargs):
        if self == registry:
            raise PermissionError(13, "Permission denied", str(registry))
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, predicate, raising)

    status = report.main(
        [
            "--models-root",
            str(models),
            "--workflows-root",
            str(workflows),
            "--code-root",
            str(code),
            "--registry",
            str(registry),
            "--json",
        ]
    )
    captured = capsys.readouterr()

    assert status == 0
    assert "cannot traverse" in captured.err
    assert str(registry) in captured.err
    payload = json.loads(captured.out)
    assert [Path(e["path"]).name for e in payload["unreferenced"]] == [
        "orphan.safetensors"
    ]


def test_warn_missing_handles_permission_error(tmp_path, monkeypatch, capsys):
    """Path.exists() raising PermissionError must warn instead of raising a traceback."""
    root = tmp_path / "models"
    root.mkdir()
    real_exists = Path.exists

    def raising(self, *args, **kwargs):
        if self == root:
            raise PermissionError(13, "Permission denied", str(root))
        return real_exists(self, *args, **kwargs)

    monkeypatch.setattr(Path, "exists", raising)

    report._warn_missing(root, "--models-root", reference_root=False)
    captured = capsys.readouterr()

    assert "cannot be accessed" in captured.err
    assert "PermissionError" in captured.err
    assert str(root) in captured.err


@pytest.mark.skipif(
    hasattr(os, "geteuid") and os.geteuid() == 0, reason="root bypasses permissions"
)
def test_an_unsearchable_parent_root_warns_without_traceback(tmp_path, capsys):
    """A real chmod-000 parent must warn and return 0, not raise from a root probe."""
    parent = tmp_path / "private"
    parent.mkdir()
    models = parent / "models"
    _write(models / "orphan.safetensors", "x" * 8)
    workflows = tmp_path / "workflows"
    workflows.mkdir()
    code = tmp_path / "code"
    code.mkdir()
    registry = tmp_path / "registry"
    registry.mkdir()
    parent.chmod(0)
    try:
        status = report.main(
            [
                "--models-root",
                str(models),
                "--workflows-root",
                str(workflows),
                "--code-root",
                str(code),
                "--registry",
                str(registry),
                "--json",
            ]
        )
    finally:
        parent.chmod(0o755)
    captured = capsys.readouterr()

    assert status == 0
    assert "Traceback" not in captured.err
    assert "cannot be accessed" in captured.err


def test_unreadable_python_source_warns_when_collecting_pack_names(
    tmp_path, monkeypatch, capsys
):
    """An unreadable backend file must not silently drop a model-pack expansion."""
    code = tmp_path / "code"
    target = _write(code / "face.py", 'FaceAnalysis(name="buffalo_l")\n')
    real_read_text = Path.read_text

    def failing_read_text(path, *args, **kwargs):
        if path == target:
            raise PermissionError(13, "Permission denied", str(target))
        return real_read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", failing_read_text)

    assert report._python_model_pack_names(code) == set()
    captured = capsys.readouterr()
    assert "cannot read" in captured.err
    assert str(target) in captured.err
    assert "more weights will look unreferenced" in captured.err


def test_walk_errors_in_model_trees_are_reported(tmp_path, monkeypatch, capsys):
    """_iter_weight_files and _tree_size must each install os.walk(onerror=…).

    Calling the two functions directly pins each guard; asserting len(warnings) >= 2 after
    classify() could not tell one missing guard from the several walks classify performs.
    """
    models = tmp_path / "models"
    _write(models / "kept.safetensors", "x" * 8)
    error = PermissionError(errno.EACCES, "Permission denied", str(models))

    real_walk = os.walk

    def failing_walk(top, *args, **kwargs):
        onerror = kwargs.pop("onerror", None)
        yield from real_walk(top, *args, **kwargs)
        if onerror is not None:
            onerror(error)

    monkeypatch.setattr(report.os, "walk", failing_walk)

    entries = list(report._iter_weight_files(models))
    iter_err = capsys.readouterr().err
    assert [Path(entry[0]).name for entry in entries] == ["kept.safetensors"]
    assert "cannot traverse" in iter_err
    assert str(models) in iter_err

    assert report._tree_size(models) == 8
    size_err = capsys.readouterr().err
    assert "cannot traverse" in size_err
    assert str(models) in size_err


def test_a_dangling_weight_symlink_can_be_the_models_root(tmp_path):
    """A dangling symlink root returns False for is_file() and is_dir(); it must still be reported."""
    link = tmp_path / "missing.safetensors"
    link.symlink_to(tmp_path / "gone.safetensors")

    result = report.classify([link], set(), set())

    assert result["total_bytes"] == 0, result
    assert [entry["path"] for entry in result["symlinked"]] == [str(link)], result
    assert result["symlinked"][0]["size"] == 0


@pytest.mark.parametrize("as_file", [False, True])
def test_a_registry_directory_scans_its_json_catalog(tmp_path, as_file):
    """`--registry DIR` ignored catalog.json while `--registry DIR/catalog.json` scanned it."""
    models = tmp_path / "models"
    _write(models / "catalog-only.safetensors", "x" * 12)
    workflows = tmp_path / "workflows"
    workflows.mkdir()
    code = tmp_path / "code"
    code.mkdir()
    registry = tmp_path / "registry"
    catalog = _write(registry / "catalog.json", '{"name": "catalog-only.safetensors"}')
    registry_arg = catalog if as_file else registry

    completed = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "report_model_usage.py"),
            "--models-root", str(models),
            "--workflows-root", str(workflows),
            "--code-root", str(code),
            "--registry", str(registry_arg),
            "--json",
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert completed.returncode == 0, completed.stderr
    payload = json.loads(completed.stdout)
    assert payload["bytes"]["code"] == _allocated(models / "catalog-only.safetensors"), payload
    assert [Path(e["path"]).name for e in payload["by_code"]] == ["catalog-only.safetensors"]


def test_a_weight_added_after_the_inventory_is_not_misreported(tmp_path, monkeypatch, capsys):
    """One inventory snapshot: a weight appearing mid-run must not be classified unreferenced."""
    models = tmp_path / "models"
    _write(models / "old.safetensors", "x" * 4)
    workflows = tmp_path / "workflows"
    _write(workflows / "wf.json", '{"name": "raced.safetensors"}')
    code = tmp_path / "code"
    code.mkdir()
    registry = tmp_path / "registry"
    registry.mkdir()
    real_collect = report.collect_references
    raced = []

    def racing_collect(*args, **kwargs):
        result = real_collect(*args, **kwargs)
        if not raced:
            raced.append(True)
            _write(models / "raced.safetensors", "x" * 8)
        return result

    monkeypatch.setattr(report, "collect_references", racing_collect)
    argv = [
        "--models-root", str(models),
        "--workflows-root", str(workflows),
        "--code-root", str(code),
        "--registry", str(registry),
        "--json",
    ]
    code_status = report.main(argv)
    payload = json.loads(capsys.readouterr().out)
    names = [Path(entry["path"]).name for entry in payload["unreferenced"]]

    assert code_status == 0, payload
    assert "old.safetensors" in names
    assert "raced.safetensors" not in names, payload


def test_an_unresolvable_weight_path_does_not_abort_the_inventory(
    tmp_path, monkeypatch
):
    """A live-tree RuntimeError from path.resolve() falls back to the lexical path."""
    models = tmp_path / "models"
    looped = _write(models / "looped.safetensors", "x" * 8)
    normal = _write(models / "normal.safetensors", "x" * 12)
    real_resolve = Path.resolve

    def raising_resolve(self, *args, **kwargs):
        if self == looped:
            raise RuntimeError(f"Symlink loop from {self}")
        return real_resolve(self, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", raising_resolve)

    result = report.classify([models], set(), set())

    assert sorted(Path(e["path"]).name for e in result["unreferenced"]) == [
        "looped.safetensors",
        "normal.safetensors",
    ]
    assert result["total_bytes"] == _allocated(looped) + _allocated(normal)


def test_a_looped_weight_symlink_is_warned_not_fatal(tmp_path, monkeypatch, capsys):
    """A symlink loop raises RuntimeError on Python <=3.12; it must warn, not abort the report."""
    models = tmp_path / "models"
    models.mkdir()
    first = models / "loop-a.safetensors"
    second = models / "loop-b.safetensors"
    first.symlink_to(second)
    second.symlink_to(first)
    _write(models / "real.safetensors", "x" * 4)
    real_resolve = Path.resolve

    def raising_resolve(self, *args, **kwargs):
        if self in (first, second):
            raise RuntimeError(f"Symlink loop from {self}")
        return real_resolve(self, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", raising_resolve)

    result = report.classify([models], set(), set())
    captured = capsys.readouterr()

    assert [Path(entry["path"]).name for entry in result["unreferenced"]] == [
        "real.safetensors"
    ]
    assert "cannot resolve symlink" in captured.err
    assert str(first) in captured.err or str(second) in captured.err


def test_an_unresolvable_linked_directory_warns_instead_of_aborting(
    tmp_path, monkeypatch, capsys
):
    """A directory symlink whose resolve() fails mid-walk must warn and skip, not abort."""
    models = tmp_path / "models"
    _write(models / "kept.safetensors", "x" * 8)
    elsewhere = tmp_path / "elsewhere"
    _write(elsewhere / "behind.safetensors", "y" * 16)
    linked = models / "linked"
    linked.symlink_to(elsewhere, target_is_directory=True)
    real_resolve = Path.resolve

    def raising_resolve(self, *args, **kwargs):
        if self == linked:
            raise RuntimeError(f"Symlink loop from {self}")
        return real_resolve(self, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", raising_resolve)

    result = report.classify([models], set(), set())
    captured = capsys.readouterr()

    assert [Path(e["path"]).name for e in result["unreferenced"]] == [
        "kept.safetensors"
    ]
    assert result["symlinked"] == []
    assert result["total_bytes"] == _allocated(models / "kept.safetensors")
    assert "cannot resolve symlink" in captured.err
    assert str(linked) in captured.err


def test_a_dangling_directory_symlink_does_not_emit_a_false_walk_warning(
    tmp_path, monkeypatch, capsys
):
    """A dangling directory link has nothing behind it: never warn that files are uncounted."""
    models = tmp_path / "models"
    _write(models / "real.safetensors", "x" * 8)
    dangling = models / "dangling"
    dangling.symlink_to(tmp_path / "missing-dir", target_is_directory=True)
    real_walk = os.walk

    def walk_with_dangling_as_dir(top, *args, **kwargs):
        for dirpath, dirnames, filenames in real_walk(top, *args, **kwargs):
            if "dangling" in filenames:
                filenames = [name for name in filenames if name != "dangling"]
                dirnames = [*dirnames, "dangling"]
            yield dirpath, dirnames, filenames

    monkeypatch.setattr(report.os, "walk", walk_with_dangling_as_dir)

    assert report._tree_size(dangling) == 0
    assert "cannot traverse" not in capsys.readouterr().err

    result = report.classify([models], set(), set())
    captured = capsys.readouterr()

    assert "cannot traverse" not in captured.err
    assert [Path(e["path"]).name for e in result["symlinked"]] == ["dangling"]
    assert [Path(e["path"]).name for e in result["unreferenced"]] == [
        "real.safetensors"
    ]


def test_hardlinked_unreferenced_alias_is_listed_but_reclaims_nothing(tmp_path):
    """A referenced weight with an unreferenced hard link: keep the basename, free no bytes."""
    models = tmp_path / "models"
    used = _write(models / "used.safetensors", "x" * 100)
    alias = models / "alias.safetensors"
    os.link(used, alias)

    result = report.classify([models], {"used.safetensors"}, set())

    assert [Path(entry["path"]).name for entry in result["unreferenced"]] == ["alias.safetensors"]
    assert result["bytes"]["workflow"] == _allocated(used)
    assert result["bytes"]["none"] == 0
    assert result["total_bytes"] == _allocated(used)
    assert result["unreferenced"][0]["size"] == 100
    assert result["unreferenced"][0]["reclaimable"] == 0
    assert result["unreferenced"][0]["nlink"] == 2
    assert result["unreferenced"][0]["shared_with"] == [str(used)]
    assert result["by_workflow"][0]["nlink"] == 2
    assert result["by_workflow"][0]["shared_with"] == [str(alias)]


def test_two_unreferenced_hardlinks_count_their_data_once(tmp_path):
    """Two unreferenced hard links: no single link is credited with freeing the inode's data."""
    models = tmp_path / "models"
    first = _write(models / "first.safetensors", "x" * 60)
    second = models / "second.safetensors"
    os.link(first, second)

    result = report.classify([models], set(), set())

    assert [Path(entry["path"]).name for entry in result["unreferenced"]] == [
        "first.safetensors",
        "second.safetensors",
    ]
    assert result["bytes"]["none"] == _allocated(first)
    assert result["total_bytes"] == _allocated(first)
    assert [entry["reclaimable"] for entry in result["unreferenced"]] == [0, 0]
    assert [entry["nlink"] for entry in result["unreferenced"]] == [2, 2]
    assert [entry["shared_with"] for entry in result["unreferenced"]] == [
        [str(second)],
        [str(first)],
    ]
    for entry in result["unreferenced"]:
        assert set(entry) == {
            "path",
            "size",
            "allocated",
            "reclaimable",
            "nlink",
            "shared_with",
        }


def test_deleting_one_unreferenced_hardlink_frees_nothing_until_the_last_link(tmp_path):
    """One surviving link still owns the inode's data; only removing the last link reclaims it."""
    models = tmp_path / "models"
    first = _write(models / "first.safetensors", "x" * 60)
    second = models / "second.safetensors"
    os.link(first, second)
    allocated = _allocated(first)
    before = report.classify([models], set(), set())

    os.unlink(first)
    after = report.classify([models], set(), set())

    assert [entry["reclaimable"] for entry in before["unreferenced"]] == [0, 0]
    assert [Path(entry["path"]).name for entry in after["unreferenced"]] == [
        "second.safetensors"
    ]
    assert before["bytes"]["none"] == allocated
    assert after["bytes"]["none"] == allocated
    assert after["total_bytes"] == allocated
    entry = after["unreferenced"][0]
    assert entry["reclaimable"] == allocated
    assert set(entry) == {"path", "size", "allocated", "reclaimable"}


def test_single_link_unreferenced_entry_keeps_its_json_shape(tmp_path):
    """Single-link inodes behave exactly as before: no link metadata, full reclaimable."""
    models = tmp_path / "models"
    weight = _write(models / "weight.safetensors", "x" * 40)

    result = report.classify([models], set(), set())

    entry = result["unreferenced"][0]
    assert set(entry) == {"path", "size", "allocated", "reclaimable"}
    assert entry["reclaimable"] == _allocated(weight)
    assert result["bytes"]["none"] == _allocated(weight)


def test_unreferenced_weight_with_external_hardlink_reclaims_nothing(tmp_path):
    """A surviving hard link outside the scanned roots means deleting the scanned one frees 0."""
    models = tmp_path / "models"
    inside = _write(models / "inside.safetensors", "x" * 80)
    os.link(inside, tmp_path / "outside.safetensors")

    result = report.classify([models], set(), set())

    assert [Path(entry["path"]).name for entry in result["unreferenced"]] == ["inside.safetensors"]
    assert result["bytes"]["none"] == 0
    entry = result["unreferenced"][0]
    assert entry["reclaimable"] == 0
    assert entry["nlink"] == 2
    assert entry["shared_with"] == []
    assert result["total_bytes"] == _allocated(inside)


@pytest.mark.parametrize("reference_kind", ["workflow", "code"])
def test_a_referenced_symlink_alias_protects_its_regular_target(tmp_path, reference_kind):
    """A workflow/code reference to the symlink also references the regular target it resolves to."""
    models = tmp_path / "models"
    models.mkdir()
    target = _write(models / "orphan.safetensors", "x" * 50)
    alias = models / "used.safetensors"
    alias.symlink_to(target)
    by_workflow = {"used.safetensors"} if reference_kind == "workflow" else set()
    by_code = {"used.safetensors"} if reference_kind == "code" else set()

    result = report.classify([models], by_workflow, by_code)

    assert [Path(e["path"]).name for e in result["symlinked"]] == ["used.safetensors"]
    bucket = result["by_workflow"] if reference_kind == "workflow" else result["by_code"]
    assert [Path(e["path"]).name for e in bucket] == ["orphan.safetensors"]
    assert result["unreferenced"] == []
    assert result["bytes"]["none"] == 0
    assert result["bytes"][reference_kind] == _allocated(target)
    assert result["total_bytes"] == _allocated(target)


def test_a_linked_directory_alias_protects_its_regular_target(tmp_path):
    """A workflow naming linked/used.safetensors must protect the target behind the linked dir."""
    models = tmp_path / "models"
    target = _write(models / "orphan.safetensors", "x" * 50)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "used.safetensors").symlink_to(target)
    (models / "linked").symlink_to(elsewhere, target_is_directory=True)
    workflows = tmp_path / "workflows"
    _write(workflows / "wf.json", '{"name": "linked/used.safetensors"}')
    code = tmp_path / "code"
    code.mkdir()
    empty = tmp_path / "empty"
    empty.mkdir()

    completed = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--models-root", str(models),
            "--workflows-root", str(workflows),
            "--code-root", str(code),
            "--registry", str(empty),
            "--json",
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert completed.returncode == 0, completed.stderr
    payload = json.loads(completed.stdout)
    assert [Path(e["path"]).name for e in payload["by_workflow"]] == ["orphan.safetensors"]
    assert payload["unreferenced"] == []
    assert payload["bytes"]["none"] == 0
    assert payload["total_bytes"] == _allocated(target)
    assert [Path(e["path"]).name for e in payload["symlinked"]] == ["linked"]


def test_a_symlinked_models_root_collects_alias_metadata(tmp_path):
    """A linked models root must also expose aliases behind it for reference propagation."""
    target = _write(tmp_path / "models" / "orphan.safetensors", "x" * 40)
    linked_source = tmp_path / "linked-source"
    linked_source.mkdir()
    (linked_source / "used.safetensors").symlink_to(target)
    root = tmp_path / "linked-root"
    root.symlink_to(linked_source, target_is_directory=True)

    assert ("used.safetensors", str(target.resolve())) in report._linked_weight_aliases([root])
    aliases: set[tuple[str, str]] = set()
    inventory = report._weight_inventory([root], aliases_out=aliases)
    assert [Path(entry[0]).name for entry in inventory] == ["linked-root"]
    assert ("used.safetensors", str(target.resolve())) in aliases


def test_a_symlinked_models_root_alias_protects_its_regular_target(tmp_path, capsys):
    """A symlinked --models-root alias is found during inventory sizing and protects its target."""
    models = tmp_path / "models"
    target = _write(models / "orphan.safetensors", "x" * 50)
    linked_source = tmp_path / "linked-source"
    linked_source.mkdir()
    (linked_source / "used.safetensors").symlink_to(target)
    root = tmp_path / "linked-root"
    root.symlink_to(linked_source, target_is_directory=True)
    workflows = tmp_path / "workflows"
    _write(workflows / "wf.json", '{"name": "used.safetensors"}')
    code = tmp_path / "code"
    code.mkdir()
    registry = tmp_path / "registry"
    registry.mkdir()

    status = report.main(
        [
            "--models-root",
            str(models),
            "--models-root",
            str(root),
            "--workflows-root",
            str(workflows),
            "--code-root",
            str(code),
            "--registry",
            str(registry),
            "--json",
        ]
    )
    payload = json.loads(capsys.readouterr().out)

    assert status == 0, payload
    assert [Path(e["path"]).name for e in payload["by_workflow"]] == [
        "orphan.safetensors"
    ]
    assert payload["unreferenced"] == []
    assert payload["bytes"]["none"] == 0
    assert [Path(e["path"]).name for e in payload["symlinked"]] == ["linked-root"]


def test_an_off_root_linked_alias_does_not_protect_a_local_weight(tmp_path):
    """An alias target outside the inventory must not protect a same-basename local weight."""
    models = tmp_path / "models"
    local = _write(models / "orphan.safetensors", "x" * 50)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    othermount = tmp_path / "othermount"
    target = _write(othermount / "orphan.safetensors", "x" * 40)
    (elsewhere / "used.safetensors").symlink_to(target)
    (models / "linked").symlink_to(elsewhere, target_is_directory=True)
    aliases = report._linked_weight_aliases([models])

    assert ("used.safetensors", str(target.resolve())) in aliases

    result = report.classify([models], {"used.safetensors"}, set(), aliases=aliases)

    assert [Path(e["path"]).name for e in result["unreferenced"]] == ["orphan.safetensors"]
    assert result["by_workflow"] == []
    assert result["bytes"]["none"] == _allocated(local)


def test_an_off_root_symlink_target_does_not_protect_a_local_same_basename_weight(
    tmp_path,
):
    """A reference to models/used -> /othermount/orphan must not protect a local orphan."""
    models = tmp_path / "models"
    local = _write(models / "orphan.safetensors", "x" * 20)
    outside = _write(tmp_path / "othermount" / "orphan.safetensors", "y" * 10)
    (models / "used.safetensors").symlink_to(outside)

    result = report.classify(
        [models],
        {"used.safetensors"},
        set(),
    )

    assert result["by_workflow"] == [], result
    assert [Path(e["path"]).name for e in result["unreferenced"]] == [
        "orphan.safetensors"
    ]
    assert result["bytes"]["none"] == _allocated(local)
    assert result["total_bytes"] == _allocated(local)
    assert result["symlinked"][0]["size"] == 10


def test_python_escaped_string_literals_are_decoded_as_references(tmp_path):
    """`MODEL = "model\\u0020v1.safetensors"` names `model v1.safetensors`; raw text misses it."""
    code = tmp_path / "code"
    source = _write(code / "loader.py", 'MODEL = "model\\u0020v1.safetensors"\n')
    assert "\\u0020" in source.read_text()

    referenced = report.collect_references(
        code, ("*.py",), {"model v1.safetensors"}
    )

    assert "model v1.safetensors" in referenced


def test_a_model_pack_directory_name_expands_to_its_weight_files(tmp_path):
    """FaceAnalysis(name="buffalo_l") loads every ONNX inside that pack directory."""
    models = tmp_path / "models"
    pack = models / "insightface" / "models" / "buffalo_l"
    first = _write(pack / "w600k_r50.onnx", "x" * 30)
    second = _write(pack / "det_10g.onnx", "x" * 20)
    code = tmp_path / "code"
    _write(code / "face.py", 'FaceAnalysis(name="buffalo_l", root="/models")\n')
    workflows = tmp_path / "workflows"
    workflows.mkdir()
    empty = tmp_path / "empty"
    empty.mkdir()

    completed = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--models-root", str(models),
            "--workflows-root", str(workflows),
            "--code-root", str(code),
            "--registry", str(empty),
            "--json",
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert completed.returncode == 0, completed.stderr
    payload = json.loads(completed.stdout)
    assert sorted(Path(e["path"]).name for e in payload["by_code"]) == [
        "det_10g.onnx",
        "w600k_r50.onnx",
    ]
    assert payload["unreferenced"] == []
    assert payload["bytes"]["none"] == 0
    assert payload["total_bytes"] == _allocated(first) + _allocated(second)


def test_a_symlinked_model_pack_directory_protects_its_target_weights(tmp_path):
    """A pack loaded through a directory alias must protect the target pack's weights.

    ``models/usedpack`` links to ``models/orphanpack`` while the Python loader names
    ``usedpack``. The symlink entry is inventoried under the alias name and the regular ONNX
    files under the target dir name; matching only lexical parent names leaves those files
    unreferenced (and reclaimable) even though the alias loads them.
    """
    models = tmp_path / "models"
    target_pack = models / "orphanpack"
    first = _write(target_pack / "w600k_r50.onnx", "x" * 30)
    second = _write(target_pack / "det_10g.onnx", "x" * 20)
    (models / "usedpack").symlink_to(target_pack, target_is_directory=True)
    code = tmp_path / "code"
    _write(code / "face.py", 'FaceAnalysis(name="usedpack", root="/models")\n')
    workflows = tmp_path / "workflows"
    workflows.mkdir()
    empty = tmp_path / "empty"
    empty.mkdir()

    completed = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--models-root", str(models),
            "--workflows-root", str(workflows),
            "--code-root", str(code),
            "--registry", str(empty),
            "--json",
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert completed.returncode == 0, completed.stderr
    payload = json.loads(completed.stdout)
    assert [Path(e["path"]).name for e in payload["symlinked"]] == ["usedpack"]
    assert sorted(Path(e["path"]).name for e in payload["by_code"]) == [
        "det_10g.onnx",
        "w600k_r50.onnx",
    ]
    assert payload["unreferenced"] == []
    assert payload["bytes"]["none"] == 0
    assert payload["total_bytes"] == _allocated(first) + _allocated(second)


def test_a_symlinked_pack_to_a_generic_target_still_protects_its_weights(tmp_path):
    """Alias targets derived from a referenced pack bypass the generic-container filter."""
    models = tmp_path / "models"
    target = models / "checkpoints"
    _write(target / "weight.safetensors", "x" * 20)
    (models / "usedpack").symlink_to(target, target_is_directory=True)
    inventory = report._weight_inventory([models])

    matched = report._model_pack_weight_names(inventory, {"usedpack"}, [models])

    assert matched == {"weight.safetensors"}


def test_an_off_root_pack_alias_does_not_protect_a_local_same_named_directory(tmp_path):
    """A symlinked pack pointing outside the scanned roots cannot protect local weights."""
    models = tmp_path / "models"
    _write(tmp_path / "outside" / "orphanpack" / "outside.onnx", "x" * 20)
    _write(models / "orphanpack" / "decoy.onnx", "x" * 12)
    (models / "usedpack").symlink_to(
        tmp_path / "outside" / "orphanpack", target_is_directory=True
    )
    inventory = report._weight_inventory([models])

    matched = report._model_pack_weight_names(inventory, {"usedpack"}, [models])

    assert matched == set()
    result = report.classify([models], set(), matched)
    assert [Path(e["path"]).name for e in result["unreferenced"]] == ["decoy.onnx"]
    assert result["by_code"] == []


def test_a_symlinked_pack_alias_only_protects_its_resolved_target_path(tmp_path):
    """Two directories sharing the target's basename must not both be protected."""
    root_a = tmp_path / "root_a"
    root_b = tmp_path / "root_b"
    _write(root_b / "orphanpack" / "target.onnx", "x" * 20)
    _write(root_a / "orphanpack" / "decoy.onnx", "x" * 12)
    (root_a / "usedpack").symlink_to(root_b / "orphanpack", target_is_directory=True)
    inventory = report._weight_inventory([root_a, root_b])

    matched = report._model_pack_weight_names(inventory, {"usedpack"}, [root_a, root_b])

    assert matched == {"target.onnx"}


def test_a_pack_name_matching_the_root_or_an_ancestor_protects_nothing(tmp_path):
    """Unrelated name= literals equal to the root or an ancestor must not match every weight.

    ``Section(name="models")`` or ``name="home"`` matched any path under ``…/home/models/…``;
    only directory components below a model root count as pack names.
    """
    models = tmp_path / "home" / "models"
    first = _write(models / "orphan.safetensors", "x" * 12)
    second = _write(models / "nested" / "nested.ckpt", "x" * 24)
    third = _write(models / "checkpoints" / "loose.ckpt", "x" * 36)
    code = tmp_path / "code"
    _write(
        code / "ui.py",
        'Section(name="models")\nHeader(name="home")\nLoader(name="nested")\n'
        'Saver(name="checkpoints")\n',
    )
    workflows = tmp_path / "workflows"
    workflows.mkdir()
    empty = tmp_path / "empty"
    empty.mkdir()

    completed = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--models-root",
            str(models),
            "--workflows-root",
            str(workflows),
            "--code-root",
            str(code),
            "--registry",
            str(empty),
            "--json",
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert completed.returncode == 0, completed.stderr
    payload = json.loads(completed.stdout)
    assert sorted(Path(e["path"]).name for e in payload["unreferenced"]) == [
        "loose.ckpt",
        "orphan.safetensors",
    ]
    assert [Path(e["path"]).name for e in payload["by_code"]] == ["nested.ckpt"]
    assert payload["bytes"]["none"] == _allocated(first) + _allocated(third)
    assert payload["total_bytes"] == _allocated(first) + _allocated(second) + _allocated(third)


def test_a_models_root_that_is_itself_a_pack_directory_protects_its_weights(tmp_path):
    """A pack used directly as --models-root must still expand to its direct child weights."""
    pack = tmp_path / "models" / "insightface" / "models" / "buffalo_l"
    first = _write(pack / "w600k_r50.onnx", "x" * 30)
    second = _write(pack / "det_10g.onnx", "x" * 20)
    code = tmp_path / "code"
    _write(code / "face.py", 'FaceAnalysis(name="buffalo_l", root="/models")\n')
    workflows = tmp_path / "workflows"
    workflows.mkdir()
    empty = tmp_path / "empty"
    empty.mkdir()

    completed = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--models-root",
            str(pack),
            "--workflows-root",
            str(workflows),
            "--code-root",
            str(code),
            "--registry",
            str(empty),
            "--json",
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert completed.returncode == 0, completed.stderr
    payload = json.loads(completed.stdout)
    assert sorted(Path(e["path"]).name for e in payload["by_code"]) == [
        "det_10g.onnx",
        "w600k_r50.onnx",
    ]
    assert payload["unreferenced"] == []
    assert payload["bytes"]["none"] == 0
    assert payload["total_bytes"] == _allocated(first) + _allocated(second)


@pytest.mark.parametrize(
    "root_name",
    ["models", "checkpoints", "loras", "ComfyUI", "home", "clip", "insightface"],
)
def test_generic_container_root_names_do_not_protect_direct_children(
    tmp_path, root_name
):
    """A name= literal equal to a generic container root must not hide its direct weights."""
    root = tmp_path / root_name
    _write(root / "orphan.safetensors", "x" * 10)
    inventory = report._weight_inventory([root])

    assert report._model_pack_weight_names(inventory, {root_name}, [root]) == set()


def test_zero_inode_filesystems_do_not_collapse_every_weight_into_one_group(
    tmp_path, monkeypatch
):
    """st_ino == 0 gives no inode identity; grouping on (dev, 0) merged distinct weights."""
    models = tmp_path / "models"
    first = _write(models / "first.safetensors", "x" * 100)
    second = _write(models / "second.safetensors", "y" * 200)
    real_stat = Path.stat
    real_lstat = Path.lstat

    class ZeroInodeStat:
        def __init__(self, real):
            self._real = real

        def __getattr__(self, name):
            if name == "st_ino":
                return 0
            return getattr(self._real, name)

    def zero_inode_stat(self, *args, **kwargs):
        return ZeroInodeStat(real_stat(self, *args, **kwargs))

    def zero_inode_lstat(self, *args, **kwargs):
        return ZeroInodeStat(real_lstat(self, *args, **kwargs))

    monkeypatch.setattr(Path, "stat", zero_inode_stat)
    monkeypatch.setattr(Path, "lstat", zero_inode_lstat)

    result = report.classify([models], set(), set())

    expected = _allocated(first) + _allocated(second)
    inventory = report._weight_inventory([models])
    assert {entry[6] for entry in inventory} == {0}
    assert result["total_bytes"] == expected
    assert result["bytes"]["none"] == expected
    assert [entry["reclaimable"] for entry in result["unreferenced"]] == [
        _allocated(first),
        _allocated(second),
    ]


def test_classify_reuses_supplied_aliases_without_rewalking(tmp_path, monkeypatch):
    """classify must not traverse linked trees again when main supplies the alias map."""
    models = tmp_path / "models"
    target = _write(models / "orphan.safetensors", "x" * 50)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "used.safetensors").symlink_to(target)
    (models / "linked").symlink_to(elsewhere, target_is_directory=True)
    aliases = {("used.safetensors", str(target.resolve()))}

    def fail_aliases(_model_roots):
        raise AssertionError("classify rewalked linked trees despite supplied aliases")

    monkeypatch.setattr(report, "_linked_weight_aliases", fail_aliases)

    result = report.classify([models], {"used.safetensors"}, set(), aliases=aliases)

    assert [Path(e["path"]).name for e in result["by_workflow"]] == [
        "orphan.safetensors"
    ]
    assert result["unreferenced"] == []
    assert result["bytes"]["none"] == 0


def test_main_walks_linked_trees_once_for_sizes_and_aliases(
    tmp_path, monkeypatch, capsys
):
    """main gets behind-link sizes and alias pairs from one linked-tree walk, not two."""
    models = tmp_path / "models"
    target = _write(models / "orphan.safetensors", "x" * 50)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "used.safetensors").symlink_to(target)
    _write(elsewhere / "behind.safetensors", "y" * 20)
    (models / "linked").symlink_to(elsewhere, target_is_directory=True)
    workflows = tmp_path / "workflows"
    _write(workflows / "wf.json", '{"name": "linked/used.safetensors"}')
    code = tmp_path / "code"
    code.mkdir()
    registry = tmp_path / "registry"
    registry.mkdir()
    walks = []
    real_walk = os.walk

    def counting_walk(top, *args, **kwargs):
        walks.append(top)
        return real_walk(top, *args, **kwargs)

    def fail_aliases(_model_roots):
        raise AssertionError("main ran a separate linked-tree alias walk")

    monkeypatch.setattr(report.os, "walk", counting_walk)
    monkeypatch.setattr(report, "_linked_weight_aliases", fail_aliases)

    status = report.main(
        [
            "--models-root",
            str(models),
            "--workflows-root",
            str(workflows),
            "--code-root",
            str(code),
            "--registry",
            str(registry),
            "--json",
        ]
    )
    payload = json.loads(capsys.readouterr().out)

    assert status == 0, payload
    linked_walks = [top for top in walks if Path(top).resolve() == elsewhere.resolve()]
    assert len(linked_walks) == 1
    assert [Path(e["path"]).name for e in payload["symlinked"]] == ["linked"]
    assert payload["symlinked"][0]["size"] == 20
    assert [Path(e["path"]).name for e in payload["by_workflow"]] == [
        "orphan.safetensors"
    ]


def test_classify_collects_linked_sizes_and_aliases_in_one_walk(tmp_path, monkeypatch):
    """classify without supplied metadata gets sizes and aliases from one linked-tree walk."""
    models = tmp_path / "models"
    target = _write(models / "orphan.safetensors", "x" * 50)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "used.safetensors").symlink_to(target)
    _write(elsewhere / "behind.safetensors", "y" * 20)
    (models / "linked").symlink_to(elsewhere, target_is_directory=True)
    walks = []
    real_walk = os.walk

    def counting_walk(top, *args, **kwargs):
        walks.append(top)
        return real_walk(top, *args, **kwargs)

    def fail_aliases(_model_roots):
        raise AssertionError("classify rewalked linked trees for alias metadata")

    monkeypatch.setattr(report.os, "walk", counting_walk)
    monkeypatch.setattr(report, "_linked_weight_aliases", fail_aliases)

    result = report.classify([models], {"used.safetensors"}, set())

    linked_walks = [top for top in walks if Path(top).resolve() == elsewhere.resolve()]
    assert len(linked_walks) == 1
    assert [Path(e["path"]).name for e in result["by_workflow"]] == [
        "orphan.safetensors"
    ]
    assert result["unreferenced"] == []
    assert result["symlinked"][0]["size"] == 20


def test_a_nested_linked_directory_alias_is_collected_in_the_same_single_walk(
    tmp_path, monkeypatch
):
    """Directory symlinks inside a linked tree still give aliases and unique bytes, once."""
    models = tmp_path / "models"
    target = _write(models / "orphan.safetensors", "x" * 50)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    nested = tmp_path / "nested"
    nested.mkdir()
    _write(nested / "behind.safetensors", "y" * 20)
    (nested / "used.safetensors").symlink_to(target)
    (elsewhere / "inner-link").symlink_to(nested, target_is_directory=True)
    (models / "linked").symlink_to(elsewhere, target_is_directory=True)
    walks = []
    real_walk = os.walk

    def counting_walk(top, *args, **kwargs):
        walks.append(Path(top).resolve())
        return real_walk(top, *args, **kwargs)

    monkeypatch.setattr(report.os, "walk", counting_walk)

    result = report.classify([models], {"used.safetensors"}, set())

    assert [Path(e["path"]).name for e in result["by_workflow"]] == [
        "orphan.safetensors"
    ]
    assert result["symlinked"][0]["size"] == 20
    assert walks.count(elsewhere.resolve()) == 1
    assert walks.count(nested.resolve()) == 1


def test_sparse_weight_reclaims_allocated_bytes_not_logical_size(tmp_path):
    """A sparse checkpoint has a large logical size but frees only its allocated blocks."""
    models = tmp_path / "models"
    sparse = models / "sparse.safetensors"
    sparse.parent.mkdir(parents=True)
    with sparse.open("wb") as handle:
        handle.truncate(8 * 1024 * 1024)

    result = report.classify([models], set(), set())

    entry = result["unreferenced"][0]
    assert entry["size"] == 8 * 1024 * 1024
    assert entry["allocated"] == _allocated(sparse)
    assert entry["reclaimable"] == _allocated(sparse)
    assert result["bytes"]["none"] == _allocated(sparse)
    assert result["total_bytes"] == _allocated(sparse)
    assert result["logical_bytes"]["none"] == 8 * 1024 * 1024
    assert result["total_logical_bytes"] == 8 * 1024 * 1024


def _run_human_report(tmp_path, models, *extra_args):
    workflows = tmp_path / "workflows"
    workflows.mkdir(exist_ok=True)
    code = tmp_path / "code"
    code.mkdir(exist_ok=True)
    registry = tmp_path / "registry"
    registry.mkdir(exist_ok=True)
    return report.main(
        [
            "--models-root",
            str(models),
            "--workflows-root",
            str(workflows),
            "--code-root",
            str(code),
            "--registry",
            str(registry),
            *extra_args,
        ]
    )


def test_human_summary_omits_reclaim_note_for_ordinary_sub_gb_entry(tmp_path, capsys):
    """Ordinary block allocation (allocated != logical size) must not trigger the reclaim note."""
    models = tmp_path / "models"
    normal = models / "normal.safetensors"
    normal.parent.mkdir(parents=True)
    normal.write_bytes(b"x" * (2 * 1024 * 1024 + 123))

    status = _run_human_report(tmp_path, models)
    out = capsys.readouterr().out

    assert status == 0
    line = next(line for line in out.splitlines() if "normal.safetensors" in line)
    assert "reclaimable" not in line
    assert "MB" in line
    assert "0.0 GB" not in out


def test_human_summary_lists_hardlink_group_and_frees_bytes_only_when_all_links_removed(
    tmp_path, capsys
):
    """Two unreferenced hard links: list both paths and state the all-links condition."""
    models = tmp_path / "models"
    first = models / "first.safetensors"
    first.parent.mkdir(parents=True)
    first.write_bytes(b"x" * (2 * 1024 * 1024 + 123))
    second = models / "second.safetensors"
    os.link(first, second)
    allocated = _allocated(first)

    status = _run_human_report(tmp_path, models)
    out = capsys.readouterr().out

    assert status == 0
    lines = [
        line
        for line in out.splitlines()
        if "first.safetensors" in line or "second.safetensors" in line
    ]
    assert len(lines) == 1
    line = lines[0]
    assert f"{report._gb(allocated)}  {first} + {second}" in line
    assert "shared inode, 2 hard links: freed only when all 2 links are removed" in line
    # Neither path is presented by itself as reclaimable.
    assert f"  {report._gb(allocated)}  {first}\n" not in out
    assert f"  {report._gb(allocated)}  {second}\n" not in out
    assert "reclaimable" not in line


def test_human_summary_ranks_shared_group_by_group_bytes_not_per_link_zero(
    tmp_path, capsys
):
    """A reclaimable shared inode must outrank a smaller single file in the top list."""
    models = tmp_path / "models"
    first = models / "first.safetensors"
    first.parent.mkdir(parents=True)
    first.write_bytes(b"x" * (2 * 1024 * 1024 + 123))
    second = models / "second.safetensors"
    os.link(first, second)
    _write(models / "small.safetensors", "y" * 100)

    status = _run_human_report(tmp_path, models, "--top", "1")
    out = capsys.readouterr().out

    assert status == 0
    assert str(first) in out and str(second) in out
    assert "small.safetensors" not in out


def test_human_summary_does_not_group_hardlinks_with_a_referenced_sibling(
    tmp_path, capsys
):
    """A referenced hard link protects the inode: the unreferenced alias frees nothing."""
    models = tmp_path / "models"
    used = models / "used.safetensors"
    used.parent.mkdir(parents=True)
    used.write_bytes(b"x" * (2 * 1024 * 1024 + 123))
    alias = models / "alias.safetensors"
    os.link(used, alias)
    workflows = tmp_path / "workflows"
    workflows.mkdir()
    _write(workflows / "wf.json", '{"ckpt": "used.safetensors"}')

    status = _run_human_report(tmp_path, models)
    out = capsys.readouterr().out

    assert status == 0
    assert "shared inode" not in out
    assert "freed only when" not in out
    alias_line = next(line for line in out.splitlines() if "alias.safetensors" in line)
    assert "reclaimable 0.0 MB" in alias_line
    assert "used.safetensors" not in alias_line


def test_human_summary_does_not_group_hardlinks_with_a_link_outside_the_roots(
    tmp_path, capsys
):
    """A link outside the scanned roots survives pruning: the scanned pair frees nothing."""
    models = tmp_path / "models"
    first = models / "first.safetensors"
    first.parent.mkdir(parents=True)
    first.write_bytes(b"x" * (2 * 1024 * 1024 + 123))
    second = models / "second.safetensors"
    os.link(first, second)
    os.link(first, tmp_path / "outside.safetensors")

    status = _run_human_report(tmp_path, models)
    out = capsys.readouterr().out

    assert status == 0
    assert "shared inode" not in out
    first_line = next(line for line in out.splitlines() if "first.safetensors" in line)
    second_line = next(line for line in out.splitlines() if "second.safetensors" in line)
    assert "reclaimable 0.0 MB" in first_line
    assert "reclaimable 0.0 MB" in second_line
    assert "referenced nowhere       : 0.0 MB" in out


def test_human_summary_omits_reclaim_note_for_sparse_entry(tmp_path, capsys):
    """A sparse entry reclaims all its allocated bytes even though its logical size is larger."""
    models = tmp_path / "models"
    sparse = models / "sparse.safetensors"
    sparse.parent.mkdir(parents=True)
    with sparse.open("wb") as handle:
        handle.truncate(8 * 1024 * 1024)

    status = _run_human_report(tmp_path, models)
    out = capsys.readouterr().out

    assert status == 0
    line = next(line for line in out.splitlines() if "sparse.safetensors" in line)
    assert "reclaimable" not in line
    assert "0.0 GB" not in out


def test_generated_catalogs_are_not_usage_evidence(tmp_path):
    """Available local files in generated catalogs must not hide prune candidates."""
    models = tmp_path / "models"
    weight = _write(models / "orphan.safetensors", "x" * 12)
    workflows = tmp_path / "workflows"
    workflows.mkdir()
    code = tmp_path / "code"
    code.mkdir()
    registry = tmp_path / "docs"
    _write(
        registry / "model_catalog.yaml",
        "meta:\n  generated_by: scripts/build_model_catalog.py\n"
        "entries:\n  orphan.safetensors:\n    used_by: []\n",
    )
    _write(registry / "MODEL_CATALOG.md", "| orphan.safetensors | local only |\n")

    completed = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--models-root", str(models),
            "--workflows-root", str(workflows),
            "--code-root", str(code),
            "--registry", str(registry),
            "--json",
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert completed.returncode == 0, completed.stderr
    payload = json.loads(completed.stdout)
    assert [Path(e["path"]).name for e in payload["unreferenced"]] == ["orphan.safetensors"]
    assert payload["by_code"] == []
    assert payload["bytes"]["none"] == _allocated(weight)


@pytest.mark.skipif(
    hasattr(os, "geteuid") and os.geteuid() == 0, reason="root bypasses permissions"
)
def test_a_weight_symlink_with_unreadable_target_is_kept_with_zero_size(tmp_path, capsys):
    """A readable link to an unsearchable target stays in the symlink bucket and warns.

    On CPython 3.12 target.exists() raises PermissionError for a target below a chmod-000
    directory, and the inventory used to drop the entry silently. Reclaim totals are unaffected
    (symlinks count 0 anyway), but the report lost the entry and understated what is behind it.
    """
    models = tmp_path / "models"
    models.mkdir()
    private = tmp_path / "private"
    private.mkdir()
    target = private / "model.safetensors"
    target.write_bytes(b"x" * 16)
    (models / "linked.safetensors").symlink_to(target)
    private.chmod(0)
    try:
        result = report.classify([models], set(), set())
    finally:
        private.chmod(0o755)
    captured = capsys.readouterr()

    assert [Path(e["path"]).name for e in result["symlinked"]] == [
        "linked.safetensors"
    ]
    assert result["symlinked"][0]["size"] == 0
    assert "cannot read symlink target" in captured.err
    assert "Traceback" not in captured.err


def test_linked_target_size_warns_when_target_is_unreadable(
    tmp_path, monkeypatch, capsys
):
    """An unreadable linked target reports 0 with a warning instead of swallowing the error."""
    target = tmp_path / "target.safetensors"
    target.write_bytes(b"x" * 16)
    real_stat = Path.stat

    def raising(self, *args, **kwargs):
        if self == target:
            raise PermissionError(13, "Permission denied", str(target))
        return real_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", raising)
    size = report._linked_target_size(str(target), set(), set())
    captured = capsys.readouterr()

    assert size == 0
    assert "cannot read symlink target" in captured.err
    assert str(target) in captured.err


@pytest.mark.skipif(
    hasattr(os, "geteuid") and os.geteuid() == 0, reason="root bypasses permissions"
)
def test_a_deferred_symlink_with_unreadable_target_warns_exactly_once(tmp_path, capsys):
    """The deferred inventory sizes a symlink once; it must not warn once per sizing pass.

    _describe_weight used to stat the target eagerly even when defer_symlink_sizes was set,
    and _linked_target_size then statted it again, emitting the same warning twice for one
    unreadable symlink target.
    """
    models = tmp_path / "models"
    models.mkdir()
    private = tmp_path / "private"
    private.mkdir()
    target = private / "model.safetensors"
    target.write_bytes(b"x" * 16)
    (models / "linked.safetensors").symlink_to(target)
    private.chmod(0)
    try:
        result = report.classify([models], set(), set())
    finally:
        private.chmod(0o755)
    captured = capsys.readouterr()

    warnings = [
        line
        for line in captured.err.splitlines()
        if "cannot read symlink target" in line
    ]
    assert len(warnings) == 1, captured.err
    assert [Path(e["path"]).name for e in result["symlinked"]] == ["linked.safetensors"]
    assert result["symlinked"][0]["size"] == 0


@pytest.mark.parametrize("as_root", [False, True])
def test_a_deferred_symlink_stays_in_one_sizing_stat(tmp_path, monkeypatch, as_root):
    """Deferred sizing must stat a symlink target once, not once eagerly and once deferred."""
    target = _write(tmp_path / "private" / "model.safetensors", "x" * 16)
    models = tmp_path / "models"
    models.mkdir()
    link = models / "linked.safetensors"
    link.symlink_to(target)
    count_calls = _count_script_stats(target, monkeypatch)
    inventory = report._weight_inventory([link] if as_root else [models])

    assert count_calls() == 1
    assert [(Path(e[0]).name, e[3], e[1]) for e in inventory] == [
        ("linked.safetensors", True, 16)
    ]


def test_describe_weight_defers_the_symlink_target_stat(tmp_path, monkeypatch):
    """Deferred descriptions carry size 0; the eager default still reports the target size."""
    target = _write(tmp_path / "elsewhere" / "model.safetensors", "x" * 16)
    models = tmp_path / "models"
    models.mkdir()
    link = models / "linked.safetensors"
    link.symlink_to(target)
    count_calls = _count_script_stats(target, monkeypatch)

    deferred = report._describe_weight(link, defer_symlink_sizes=True)
    assert deferred is not None
    assert deferred[1] == 0
    assert count_calls() == 0

    eager = report._describe_weight(link)
    assert eager is not None
    assert eager[1] == 16
    assert count_calls() == 1


@pytest.mark.skipif(
    hasattr(os, "geteuid") and os.geteuid() == 0, reason="root bypasses permissions"
)
def test_an_unsearchable_model_subdirectory_warns_instead_of_crashing(tmp_path, capsys):
    """A readable-but-not-searchable directory must not abort the report or vanish silently.

    On CPython 3.12 candidate.is_symlink() raises PermissionError for the nested directory and
    _describe_weight drops the weight inside the directory; both used to vanish silently.
    """
    models = tmp_path / "models"
    private = models / "private"
    nested = private / "nested"
    nested.mkdir(parents=True)
    hidden = private / "hidden.safetensors"
    hidden.write_bytes(b"x" * 20)
    (nested / "deep.safetensors").write_bytes(b"y" * 20)
    private.chmod(0o444)
    try:
        result = report.classify([models], set(), set())
    finally:
        private.chmod(0o755)
    captured = capsys.readouterr()

    assert result["unreferenced"] == []
    assert result["symlinked"] == []
    assert "Traceback" not in captured.err
    assert "cannot traverse" in captured.err
    assert str(hidden) in captured.err


def test_a_pack_named_models_root_protects_nested_weights(tmp_path):
    """A models root that is itself the referenced pack must protect weights below it too."""
    root = tmp_path / "buffalo_l"
    _write(root / "sub" / "w600k_r50.onnx", "x" * 30)
    inventory = report._weight_inventory([root])

    matched = report._model_pack_weight_names(inventory, {"buffalo_l"}, [root])
    result = report.classify([root], set(), matched)

    assert matched == {"w600k_r50.onnx"}
    assert [Path(e["path"]).name for e in result["by_code"]] == ["w600k_r50.onnx"]
    assert result["unreferenced"] == []


def test_a_generic_container_models_root_is_not_treated_as_a_pack(tmp_path):
    """Dropping the direct-child restriction must not let a generic root protect everything."""
    root = tmp_path / "models"
    _write(root / "sub" / "weight.safetensors", "x" * 20)
    inventory = report._weight_inventory([root])

    matched = report._model_pack_weight_names(inventory, {"models"}, [root])

    assert matched == set()


@pytest.mark.skipif(
    hasattr(os, "geteuid") and os.geteuid() == 0, reason="root bypasses permissions"
)
def test_an_unsearchable_subdirectory_in_a_linked_tree_warns(tmp_path, capsys):
    """A weight alias under a readable-but-not-searchable directory must warn, not vanish."""
    models = tmp_path / "models"
    models.mkdir()
    orphan = _write(models / "orphan.safetensors", "x" * 20)
    elsewhere = tmp_path / "elsewhere"
    private = elsewhere / "private"
    private.mkdir(parents=True)
    (private / "used.safetensors").symlink_to(orphan)
    (models / "linked").symlink_to(elsewhere, target_is_directory=True)
    private.chmod(0o444)
    try:
        aliases = report._linked_weight_aliases([models])
    finally:
        private.chmod(0o755)
    captured = capsys.readouterr()

    assert aliases == set()
    assert "cannot traverse" in captured.err
    assert str(models / "linked" / "private" / "used.safetensors") in captured.err


@pytest.mark.skipif(
    hasattr(os, "geteuid") and os.geteuid() == 0, reason="root bypasses permissions"
)
def test_tree_size_warns_for_an_unsearchable_subdirectory(tmp_path, capsys):
    """_tree_size must warn when a file behind a link cannot be inspected."""
    target = tmp_path / "target"
    private = target / "private"
    private.mkdir(parents=True)
    hidden = private / "hidden.safetensors"
    hidden.write_bytes(b"x" * 16)
    private.chmod(0o444)
    try:
        size = report._tree_size(target)
    finally:
        private.chmod(0o755)
    captured = capsys.readouterr()

    assert size == 0
    assert "cannot traverse" in captured.err
    assert str(hidden) in captured.err


def test_main_reads_each_python_code_file_once(tmp_path, monkeypatch, capsys):
    """One pass over --code-root feeds both weight references and name= pack literals."""
    models = tmp_path / "models"
    _write(models / "buffalo_l" / "w600k_r50.onnx", "x" * 20)
    _write(models / "orphan.safetensors", "y" * 30)
    code = tmp_path / "code"
    source = _write(
        code / "face.py",
        'FaceAnalysis(name="buffalo_l")\nMODEL = "orphan.safetensors"\n',
    )
    workflows = tmp_path / "workflows"
    workflows.mkdir()
    registry = tmp_path / "registry"
    registry.mkdir()
    real_read_text = Path.read_text
    reads = 0

    def counting_read_text(self, *args, **kwargs):
        nonlocal reads
        if self == source:
            reads += 1
        return real_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", counting_read_text)

    status = report.main(
        [
            "--models-root",
            str(models),
            "--workflows-root",
            str(workflows),
            "--code-root",
            str(code),
            "--registry",
            str(registry),
            "--json",
        ]
    )
    captured = capsys.readouterr()

    assert status == 0
    assert reads == 1
    payload = json.loads(captured.out)
    assert sorted(Path(e["path"]).name for e in payload["by_code"]) == [
        "orphan.safetensors",
        "w600k_r50.onnx",
    ]
    assert payload["unreferenced"] == []


def test_main_warns_once_for_an_unreadable_python_source(tmp_path, monkeypatch, capsys):
    """An unreadable .py file warns once, not once per old pass."""
    models = tmp_path / "models"
    models.mkdir()
    code = tmp_path / "code"
    source = _write(code / "loader.py", 'FaceAnalysis(name="buffalo_l")\n')
    workflows = tmp_path / "workflows"
    workflows.mkdir()
    registry = tmp_path / "registry"
    registry.mkdir()
    real_read_text = Path.read_text

    def failing_read_text(self, *args, **kwargs):
        if self == source:
            raise PermissionError(13, "Permission denied", str(source))
        return real_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", failing_read_text)

    status = report.main(
        [
            "--models-root",
            str(models),
            "--workflows-root",
            str(workflows),
            "--code-root",
            str(code),
            "--registry",
            str(registry),
            "--json",
        ]
    )
    captured = capsys.readouterr()

    assert status == 0
    assert captured.err.count("cannot read") == 1
    assert json.loads(captured.out)["by_code"] == []


def test_main_warns_about_unparseable_python_for_pack_literals(tmp_path, capsys):
    """A syntax error in a code file skips name= packs; say so instead of hiding the hole."""
    models = tmp_path / "models"
    _write(models / "buffalo_l" / "w600k_r50.onnx", "x" * 20)
    _write(models / "direct.safetensors", "y" * 30)
    code = tmp_path / "code"
    source = _write(
        code / "broken.py",
        "import insightface\n"
        'app = FaceAnalysis(name="buffalo_l")\n'
        'MODEL = "direct.safetensors"\n'
        "def broken(:\n"
        "    pass\n",
    )
    workflows = tmp_path / "workflows"
    workflows.mkdir()
    registry = tmp_path / "registry"
    registry.mkdir()

    status = report.main(
        [
            "--models-root",
            str(models),
            "--workflows-root",
            str(workflows),
            "--code-root",
            str(code),
            "--registry",
            str(registry),
            "--json",
        ]
    )
    captured = capsys.readouterr()

    assert status == 0
    assert "Traceback" not in captured.err
    assert "cannot parse" in captured.err
    assert str(source) in captured.err
    assert "SyntaxError" in captured.err
    assert "decoded strings and name= pack literals were skipped" in captured.err
    assert captured.err.count("cannot parse") == 1
    payload = json.loads(captured.out)
    # Raw text scanning still finds a direct weight filename in the unparseable file.
    assert [Path(e["path"]).name for e in payload["by_code"]] == ["direct.safetensors"]
    # The skipped pack literal is why w600k_r50.onnx cannot be attributed; the warning says so.
    assert sorted(Path(e["path"]).name for e in payload["unreferenced"]) == [
        "w600k_r50.onnx"
    ]


def test_collect_references_warns_about_unparseable_python(tmp_path, capsys):
    """The decoded-string reload path warns too, naming the file and exception class."""
    code = tmp_path / "code"
    source = _write(
        code / "broken.py",
        'MODEL = "direct.safetensors"\nFaceAnalysis(name="buffalo_l")\ndef broken(:\n',
    )

    found = report.collect_references(code, ("*.py",), {"direct.safetensors"})
    captured = capsys.readouterr()

    assert found == {"direct.safetensors"}
    assert captured.err.count("cannot parse") == 1
    assert str(source) in captured.err
    assert "SyntaxError" in captured.err
    assert "decoded strings and name= pack literals were skipped" in captured.err
