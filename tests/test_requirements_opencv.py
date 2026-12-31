"""Contract tests for OpenCV pins in the requirements manifests (issue #385).

``opencv-python`` and ``opencv-python-headless`` (and the contrib variants) both
install the same ``cv2`` module into site-packages, so pinning two of them makes
the effective build depend on installation order. The backend only uses
headless-compatible cv2 APIs; keep the headless wheel and never pin a second
OpenCV distribution.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

OPENCV_DISTRIBUTIONS = {
    "opencv-python",
    "opencv-python-headless",
    "opencv-contrib-python",
    "opencv-contrib-python-headless",
}


def _pinned_names(path: Path) -> set[str]:
    names = set()
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line or line.startswith("-"):
            continue
        match = re.match(r"^([A-Za-z0-9][A-Za-z0-9._-]*)", line)
        if match:
            names.add(re.sub(r"[-_.]+", "-", match.group(1)).lower())
    return names


def test_requirements_pin_at_most_one_opencv_distribution():
    for requirements in sorted(ROOT.glob("requirements*.txt")):
        pinned = _pinned_names(requirements) & OPENCV_DISTRIBUTIONS
        assert (
            len(pinned) <= 1
        ), f"{requirements.name} pins conflicting OpenCV distributions: {sorted(pinned)}"


def test_requirements_keep_headless_opencv():
    pinned = _pinned_names(ROOT / "requirements.txt")

    assert "opencv-python-headless" in pinned
    assert "opencv-python" not in pinned
