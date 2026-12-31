# AI Agent Guide: Self-Analysis System Demo

This document provides context, commands, and standards for AI agents working on the "Self-Analysis System Demo" project.
Project Type: Desktop GUI Application (PyQt5 + qfluentwidgets + YOLO/OpenCV).

## 1. Project Structure
- `main.py`: Application entry point. Sets up the main window and navigation.
- `app/`: Main application source code.
  - `camera_thread.py`: `QThread` subclass for background video capture and processing.
  - `view/`: UI interface definitions.
    - `monitor_interface.py`: Real-time camera feed and attention monitoring tab.
    - `report_interface.py`: Analysis report tab (`QWebEngineView` + local HTML/ECharts in `web/`).
- `runs/`, `weights/`: (Implied) Directories for the expression model and inference results.

## 2. Build & Run Commands

### Environment Setup
Top-level dependencies are pinned in `requirements.txt` (Python 3.10):
```bash
pip install -r requirements.txt
```
*Note: PyTorch dependencies may vary based on hardware (CUDA). Platforms other than Apple Silicon use `numpy` 1.26 / `opencv` 4.11 / `mediapipe` 0.10.21; that set is verified on Linux x86_64 by the `Dockerfile` (runs `pytest` headless under Xvfb), not on Windows.*

### Execution
Run the application:
```bash
python main.py
```
*Note: Ensure a webcam is available or modify `camera_thread.py` to use a video file.*

### Testing & Linting
**Status**: `pytest` tests live in `tests/`; run `python -m pytest` from the repo root. No linter is configured.
- **Syntax Check**: `python -m py_compile main.py`
- **Recommended**: Use `flake8` or `ruff` for ad-hoc style checks if modifying core logic.
- **CI**: `.github/workflows/tests.yml` builds the `Dockerfile` and runs `pytest` in it (Linux x86_64) on every pull request and every push to `main`. The weights are not in git, so tests marked `needs_weights` are skipped there, as are macOS-only tests: run the full suite locally before merging changes to the camera, model or recording flow.

## 3. Code Style & Conventions

### Python Conventions
- **Naming**:
  - Classes: `PascalCase` (e.g., `MainWindow`, `MonitorInterface`, `CameraThread`)
  - Functions/Variables: `snake_case` (e.g., `init_navigation`, `update_frame`, `video_label`)
  - Private Members: `_underscore_prefix` (e.g., `_run_flag`, `_on_clicked`)
  - Signals: `snake_case` + `_signal` suffix (e.g., `change_pixmap_signal`)
- **Type Hints**: Strongly encouraged for function arguments and return types.
  - Example: `def update_image(self, image: QImage) -> None:`
- **Imports**: Grouped: Stdlib -> Third-party (PyQt, cv2) -> Local (`app.*`).
  - Prefer explicit imports over wildcards (`from PyQt5.QtCore import Qt` NOT `from PyQt5.QtCore import *`).

### UI/PyQt Patterns
- **Threading**: heavy CV/ML operations MUST run in `QThread` (e.g., `CameraThread`) to avoid freezing the UI.
- **Signals/Slots**: Use `pyqtSignal` to communicate between threads and UI.
  - *Never* update UI widgets directly from a background thread. Emit a signal with data instead.
- **Fluent Widgets**: Use `qfluentwidgets` components (`CardWidget`, `PrimaryPushButton`, `SubtitleLabel`) for consistent styling.

### YOLO/OpenCV Integration
- **Input**: OpenCV reads images in BGR format.
- **Display**: Convert BGR to RGB before creating `QImage`/`QPixmap` for Qt display.
  - `rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)`
- **Inference**: Run inference frame-by-frame in `run()` method of `CameraThread`.

## 4. Feature Implementation Guidelines (Student Analysis)
- **Context**: Adapted from driver fatigue detection.
- **Terminology**:
  - "Driver" -> "Student"
  - "Fatigue" -> "Distraction" / "Inattention"
  - "Drowsy" -> "Unfocused" / "Sleepy"
- **Metrics**: Focus duration, distraction frequency, head pose estimation (optional).

## 5. Critical Constraints
- **Do NOT** block the main thread.
- **Do NOT** hardcode absolute file paths. Use `os.path` or `pathlib`.
- **Do NOT** commit large weight files (`.pt`, `.onnx`). Add them to `.gitignore`.

## Agent skills

### Issue tracker

Issues live in GitHub Issues for CderF/Onlineclass-student-self-analysis- (via `gh` CLI). See `docs/agents/issue-tracker.md`.

### Triage labels

Default five-role vocabulary (needs-triage, needs-info, ready-for-agent, ready-for-human, wontfix). See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: one `GLOSSARY.md` + `docs/adr/` at the repo root. See `docs/agents/domain.md`.
