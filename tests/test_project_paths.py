"""The path seam must be configurable without changing an unconfigured checkout.

``project_paths`` used to resolve every operational path inside the checkout, so a
deployment could not keep persistent data outside its own source tree (see
``docs/RUNTIME_LAYOUT.md``). Each helper now takes an environment override whose
default is the historical behaviour, which is what these tests pin: unset means
"exactly where it used to be", set means "there", and a blank value is not an override.
"""

import sys
from pathlib import Path

import pytest

BACKEND_DIR = Path(__file__).parent.parent / "src" / "backend"
sys.path.insert(0, str(BACKEND_DIR))

import project_paths  # noqa: E402  (needs the path setup above)

CHECKOUT = project_paths.checkout_root()


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    """No ambient overrides: the production env file must not leak into these tests."""
    for var in (
        "OELALA_DATA_DIR",
        "OELALA_LOGS_DIR",
        "OELALA_WORKFLOWS_DIR",
        "OELALA_FRONTEND_DIR",
        "OELALA_MEDIA_DIR",
        "COMFYUI_DIR",
        "COMFYUI_OUTPUT_DIR",
        "COMFYUI_LORAS_DIR",
        "OELALA_UPLOAD_DIR",
        "OELALA_GENERATED_DIR",
        "OELALA_TOOLKIT_DIR",
        "LORA_SSD_DIR",
        "OELALA_LORA_SSD_DIR",
    ):
        monkeypatch.delenv(var, raising=False)
    # Module-global state too: one test's relative override must not silence another test's
    # warning, and a failure mid-test must not leak into the next one.
    project_paths._WARNED_RELATIVE.clear()
    yield monkeypatch
    project_paths._WARNED_RELATIVE.clear()


def test_defaults_stay_inside_the_checkout(clean_env):
    """Unconfigured behaviour is unchanged — this is the compatibility contract."""
    assert project_paths.data_dir() == CHECKOUT / "data"
    assert project_paths.logs_dir() == CHECKOUT / "logs"
    assert project_paths.workflows_dir() == CHECKOUT / "workflows"
    assert project_paths.frontend_dir() == CHECKOUT / "src" / "frontend"
    assert project_paths.comfyui_dir() == CHECKOUT / "ComfyUI"
    assert project_paths.comfyui_output_dir() == CHECKOUT / "ComfyUI" / "output"
    assert (
        project_paths.comfyui_loras_dir() == CHECKOUT / "ComfyUI" / "models" / "loras"
    )
    assert project_paths.media_generated_dir() == CHECKOUT / "media" / "generated"


@pytest.mark.parametrize(
    "env_var,helper",
    [
        ("OELALA_DATA_DIR", "data_dir"),
        ("OELALA_LOGS_DIR", "logs_dir"),
        ("OELALA_WORKFLOWS_DIR", "workflows_dir"),
        ("OELALA_FRONTEND_DIR", "frontend_dir"),
        ("OELALA_MEDIA_DIR", "media_generated_dir"),
        ("COMFYUI_DIR", "comfyui_dir"),
        ("COMFYUI_OUTPUT_DIR", "comfyui_output_dir"),
        ("COMFYUI_LORAS_DIR", "comfyui_loras_dir"),
    ],
)
def test_override_moves_the_path_out_of_the_checkout(
    clean_env, tmp_path, env_var, helper
):
    target = tmp_path / "runtime"
    clean_env.setenv(env_var, str(target))
    resolved = getattr(project_paths, helper)()
    assert resolved == target
    assert CHECKOUT not in resolved.parents, "an override must leave the checkout"


def test_blank_override_is_not_an_override(clean_env):
    """A trailing empty line in an env file must not become the working directory."""
    clean_env.setenv("OELALA_DATA_DIR", "   ")
    assert project_paths.data_dir() == CHECKOUT / "data"


def test_relative_override_is_refused_with_a_warning(clean_env, caplog):
    """A relative root would resolve against the service's cwd — the opposite of the goal."""
    clean_env.setenv("OELALA_DATA_DIR", "oelala-data")
    with caplog.at_level("WARNING"):
        resolved = project_paths.data_dir()
    assert resolved == CHECKOUT / "data", (
        "the default must win over an unusable override"
    )
    assert any(
        "not an absolute path" in record.getMessage() for record in caplog.records
    ), "the operator must be told, not silently ignored"


def test_relative_override_warns_only_once(clean_env, caplog):
    """Every helper calls _override on every call; one mistake must not flood the log."""
    clean_env.setenv("OELALA_DATA_DIR", "somewhere")
    with caplog.at_level("WARNING"):
        project_paths.data_dir()
        project_paths.data_dir()
        project_paths.data_dir()
    warnings = [r for r in caplog.records if "not an absolute path" in r.getMessage()]
    assert len(warnings) == 1, f"expected one warning, got {len(warnings)}"


@pytest.mark.parametrize(
    "env_var,helper",
    [
        ("OELALA_UPLOAD_DIR", project_paths.uploads_dir),
        ("OELALA_GENERATED_DIR", project_paths.generated_dir),
        ("OELALA_TOOLKIT_DIR", project_paths.toolkit_dir),
    ],
)
def test_runtime_dir_overrides_move_the_path(clean_env, tmp_path, env_var, helper):
    """The three paths that kept production data on volatile /tmp and the checkout."""
    target = tmp_path / env_var.lower()
    clean_env.setenv(env_var, str(target))
    assert helper() == target


@pytest.mark.parametrize("blank", ["", "   "])
def test_a_blank_toolkit_override_is_unset_not_the_cwd(clean_env, blank):
    """`OELALA_TOOLKIT_DIR=` in an env file must not resolve to the working directory."""
    clean_env.setenv("OELALA_TOOLKIT_DIR", blank)
    resolved = project_paths.toolkit_dir()
    assert resolved.is_absolute(), resolved
    assert resolved != Path("."), resolved
    assert resolved.name == "ai-toolkit"


def test_a_relative_toolkit_override_is_refused(clean_env, caplog):
    clean_env.setenv("OELALA_TOOLKIT_DIR", "somewhere-relative")
    project_paths._WARNED_RELATIVE.clear()
    with caplog.at_level("WARNING"):
        resolved = project_paths.toolkit_dir()
    assert "somewhere-relative" not in str(resolved)
    assert any("not an absolute path" in r.getMessage() for r in caplog.records)


def test_the_toolkit_run_script_follows_the_override(clean_env, tmp_path):
    """Moving the toolkit directory must move everything derived from it, not just the python.

    The module is loaded as a *separate copy* under its own name: reloading the real one would
    discard whatever the test session's conftest arranged at import time (it redirects the job
    directories away from the checkout), which is a side effect a unit test must not have.
    """
    import importlib.util
    import sys as _sys

    target = tmp_path / "toolkit"
    clean_env.setenv("OELALA_TOOLKIT_DIR", str(target))

    module_path = (
        Path(__file__).resolve().parent.parent
        / "src"
        / "backend"
        / "face_train_service.py"
    )

    def load(name: str):
        spec = importlib.util.spec_from_file_location(name, module_path)
        module = importlib.util.module_from_spec(spec)
        _sys.modules[name] = module
        spec.loader.exec_module(module)
        return module

    try:
        module = load("face_train_service_toolkit_probe")
        assert module.TOOLKIT_DIR == target
        assert module.TOOLKIT_RUN == target / "run.py"
        assert module.TOOLKIT_PYTHON == target / ".venv" / "bin" / "python"

        # The consumer must go through the seam, not a raw os.getenv: a blank value there would
        # become the working directory instead of "unset".
        clean_env.setenv("OELALA_TOOLKIT_DIR", "")
        blank = load("face_train_service_blank_probe")
        assert blank.TOOLKIT_DIR.name == "ai-toolkit", blank.TOOLKIT_DIR
        assert blank.TOOLKIT_DIR.is_absolute(), blank.TOOLKIT_DIR
        _sys.modules.pop("face_train_service_blank_probe", None)
    finally:
        _sys.modules.pop("face_train_service_toolkit_probe", None)


def test_runtime_dirs_keep_their_historic_defaults(clean_env):
    """Unset must reproduce the old behaviour exactly, or this is not a safe refactor."""
    assert project_paths.uploads_dir() == Path("/tmp/oelala_uploads")
    assert project_paths.generated_dir() == Path("/tmp/oelala_generated")
    assert project_paths.toolkit_dir() == CHECKOUT / "external" / "ai-toolkit"


def test_home_relative_override_is_expanded(clean_env):
    clean_env.setenv("OELALA_DATA_DIR", "~/oelala-data")
    assert project_paths.data_dir() == Path("~/oelala-data").expanduser()


def test_output_and_loras_follow_a_moved_comfyui(clean_env, tmp_path):
    """Moving ComfyUI must carry its output and LoRA directories with it."""
    comfy = tmp_path / "comfy"
    clean_env.setenv("COMFYUI_DIR", str(comfy))
    assert project_paths.comfyui_output_dir() == comfy / "output"
    assert project_paths.comfyui_loras_dir() == comfy / "models" / "loras"


def test_explicit_output_override_beats_the_comfyui_root(clean_env, tmp_path):
    clean_env.setenv("COMFYUI_DIR", str(tmp_path / "comfy"))
    clean_env.setenv("COMFYUI_OUTPUT_DIR", str(tmp_path / "elsewhere"))
    assert project_paths.comfyui_output_dir() == tmp_path / "elsewhere"


def test_the_lora_ssd_root_keeps_its_historical_default(clean_env):
    """Outside the checkout on purpose: the Wan LoRA library lives on its own volume."""
    assert project_paths.lora_ssd_dir() == Path("/mnt/ssd/loras")


@pytest.mark.parametrize("var", ["LORA_SSD_DIR", "OELALA_LORA_SSD_DIR"])
def test_either_lora_ssd_name_is_honoured(clean_env, tmp_path, var):
    """`LORA_SSD_DIR` is what lora_utils already used; the namespaced name is the alternative."""
    target = tmp_path / "ssd-loras"
    clean_env.setenv(var, str(target))
    assert project_paths.lora_ssd_dir() == target


def test_the_lora_ssd_override_follows_the_seam(clean_env, caplog):
    """Blank is unset and a relative value is refused — the same contract as every other key."""
    clean_env.setenv("LORA_SSD_DIR", "   ")
    assert project_paths.lora_ssd_dir() == Path("/mnt/ssd/loras")

    clean_env.setenv("LORA_SSD_DIR", "relative/loras")
    project_paths._WARNED_RELATIVE.clear()
    with caplog.at_level("WARNING"):
        resolved = project_paths.lora_ssd_dir()
    assert resolved == Path("/mnt/ssd/loras")
    assert any("not an absolute path" in r.getMessage() for r in caplog.records)
