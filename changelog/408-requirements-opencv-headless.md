### Fixed
- Drop the duplicate `opencv-python` pin from `requirements.txt` and keep `opencv-python-headless==5.1.0.95` as the single OpenCV distribution (both wheels install the same `cv2` module, so the effective build depended on installation order). Add `tests/test_requirements_opencv.py` to guard the contract.
