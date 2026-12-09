"""Paths inside this checkout — the single source of truth.

Every operational path the backend uses is derived from the checkout this module lives in,
so a second clone or a git worktree reads and writes its own files instead of the first
deployment's (AGENTS.md rule 6: no environment-specific paths in committed code).

These replaced absolute ``/home/<user>/oelala/...`` literals spread over ``app.py``,
``admin_api.py`` and ``websocket_handler.py``. On the production checkout the resolved
values are identical to the old literals; anywhere else they point at that checkout, which
is the point — previously a worktree silently shared the production data directory.

Each helper accepts an environment override so a deployment can keep persistent data
outside the source tree (see ``docs/RUNTIME_LAYOUT.md`` and #282). **Unset means the
historical behaviour** — the path resolves exactly as before — so an unconfigured clone keeps
working and a configured one stops writing into its own source. Nine of the eleven resolve
inside the checkout when unset; ``uploads_dir`` and ``generated_dir`` default to ``/tmp``, which
is volatile storage and should be configured in any real deployment.

Not covered here yet, because they are not checkout-relative and need configuration:
third-party binaries inside a virtualenv (``yt-dlp``) and the MinIO data directory.
"""

import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)


#: Variables already warned about. Every helper calls _override on every call, so an
#: unconditional warning turns one misconfiguration into a stream of identical lines.
_WARNED_RELATIVE: set[str] = set()


def _override(env_var: str, default: Path) -> Path:
    """Return ``$env_var`` when it is set, else ``default``.

    Only absolute paths are accepted. Empty/whitespace counts as unset, and a *relative*
    value is refused with a warning rather than honoured: a relative root would resolve
    against whatever working directory the service happens to have — for a systemd unit
    often ``/`` — which is precisely the unpredictable location this module exists to
    remove. ``~`` is expanded so an operator can still write a home-relative root.
    """
    raw = os.getenv(env_var, "").strip()
    if not raw:
        return default
    candidate = Path(raw).expanduser()
    if not candidate.is_absolute():
        if env_var in _WARNED_RELATIVE:
            return default
        _WARNED_RELATIVE.add(env_var)
        logger.warning(
            "%s=%r is not an absolute path; falling back to %s. A relative root would make "
            "every derived path depend on the service's working directory.",
            env_var,
            raw,
            default,
        )
        return default
    return candidate


#: Root of the checkout that contains this module (``<repo>/src/backend/project_paths.py``).
CHECKOUT_ROOT = Path(__file__).resolve().parents[2]


def checkout_root() -> Path:
    """Root of the checkout this backend runs from."""
    return CHECKOUT_ROOT


def data_dir() -> Path:
    """Persistent JSON state written at runtime (jobs, stats, settings).

    Override: ``OELALA_DATA_DIR``.
    """
    return _override("OELALA_DATA_DIR", CHECKOUT_ROOT / "data")


def logs_dir() -> Path:
    """Runtime logs written by the backend.

    Override: ``OELALA_LOGS_DIR``.
    """
    return _override("OELALA_LOGS_DIR", CHECKOUT_ROOT / "logs")


def workflows_dir() -> Path:
    """ComfyUI workflow registry and templates.

    Override: ``OELALA_WORKFLOWS_DIR``.
    """
    return _override("OELALA_WORKFLOWS_DIR", CHECKOUT_ROOT / "workflows")


def frontend_dir() -> Path:
    """Built frontend assets served by the backend.

    Override: ``OELALA_FRONTEND_DIR``.
    """
    return _override("OELALA_FRONTEND_DIR", CHECKOUT_ROOT / "src" / "frontend")


def comfyui_dir() -> Path:
    """Local ComfyUI installation.

    Override: ``COMFYUI_DIR``. The output and LoRA helpers follow it unless they carry
    an override of their own.
    """
    return _override("COMFYUI_DIR", CHECKOUT_ROOT / "ComfyUI")


def comfyui_output_dir() -> Path:
    """ComfyUI's output directory (canonical media location).

    Override: ``COMFYUI_OUTPUT_DIR``; defaults to ``<comfyui_dir>/output``.
    """
    return _override("COMFYUI_OUTPUT_DIR", comfyui_dir() / "output")


def comfyui_loras_dir() -> Path:
    """LoRA models available to local workflows.

    Override: ``COMFYUI_LORAS_DIR``; defaults to ``<comfyui_dir>/models/loras``.
    """
    return _override("COMFYUI_LORAS_DIR", comfyui_dir() / "models" / "loras")


def uploads_dir() -> Path:
    """Where user uploads are written.

    Override: ``OELALA_UPLOAD_DIR``. Unset keeps the historical location, which is volatile — a
    reboot or a tmpfiles sweep removes user data — so a real deployment should set it.
    """
    return _override("OELALA_UPLOAD_DIR", Path("/tmp/oelala_uploads"))


def generated_dir() -> Path:
    """Where generated media is written locally.

    Override: ``OELALA_GENERATED_DIR``. Same caveat as :func:`uploads_dir`: the default is
    volatile storage, kept for compatibility only.
    """
    return _override("OELALA_GENERATED_DIR", Path("/tmp/oelala_generated"))


def toolkit_dir() -> Path:
    """The third-party training toolkit (ai-toolkit) used for face LoRA jobs.

    Override: ``OELALA_TOOLKIT_DIR``. The default stays inside the checkout, which is why 8.8 GB
    of tooling currently cannot leave it.
    """
    return _override("OELALA_TOOLKIT_DIR", CHECKOUT_ROOT / "external" / "ai-toolkit")


def media_generated_dir() -> Path:
    """Generated media on local storage.

    Override: ``OELALA_MEDIA_DIR``.
    """
    return _override("OELALA_MEDIA_DIR", CHECKOUT_ROOT / "media" / "generated")


#: Env var listing the mounts the admin panel reports usage for, as ``name=path`` pairs.
DISK_ROOTS_ENV = "ADMIN_DISK_ROOTS"


def disk_usage_roots() -> list[tuple[str, str]]:
    """Mounts to report disk usage for, as ``(name, path)`` pairs.

    Deployments differ in where their data lives — the production box keeps models on a
    separate mount, a container has none of them. ``ADMIN_DISK_ROOTS`` takes a comma
    separated ``name=path`` list (``root=/,data=/mnt/data``); the default reports the root
    filesystem and the running user's home, which exist everywhere and need no literal.

    Malformed entries are skipped with a warning instead of failing the panel: a typo in a
    monitoring setting must not take the health endpoint down.
    """
    raw = os.getenv(DISK_ROOTS_ENV, "").strip()
    if not raw:
        return [("root", "/"), ("home", str(Path.home()))]

    pairs: list[tuple[str, str]] = []
    for entry in raw.split(","):
        name, _, path = entry.strip().partition("=")
        name, path = name.strip(), path.strip()
        if not name or not path:
            logger.warning(
                "⚠️ %s: skipping malformed entry %r (expected name=path)",
                DISK_ROOTS_ENV,
                entry,
            )
            continue
        pairs.append((name, path))
    return pairs or [("root", "/"), ("home", str(Path.home()))]


#: Env var pointing at an extra LoRA root outside the checkout.
LORA_SSD_DIR_ENV = "LORA_SSD_DIR"


def lora_ssd_dir() -> Path | None:
    """The extra LoRA mount, or ``None`` when nothing is configured.

    LoRA libraries are large and deployments often keep them on a separate mount, so
    the location is configuration. Unset means the checkout's own
    ``ComfyUI/models/loras`` is the only source, which is what a fresh clone and a
    worktree should get anyway.
    """
    raw = os.getenv(LORA_SSD_DIR_ENV, "").strip()
    return Path(raw) if raw else None


def lora_roots() -> list[Path]:
    """Every directory LoRAs are read from: the checkout first, then the mount."""
    roots = [comfyui_loras_dir()]
    extra = lora_ssd_dir()
    if extra is not None:
        roots.append(extra)
    return roots
