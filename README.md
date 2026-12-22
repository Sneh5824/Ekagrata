# EKAGRATA

Athlete Digital Twin + Motion Shadow for the badminton forehand smash (Robofest Gujarat 6.0).

Pipeline (planned): camera + 3 wearable IMUs (BNO055 + ESP32, ESP-NOW → USB receiver) → sync → fusion →
joint angles / racket state → Digital Twin → smash simulation → ML → optimization.

Current state: **Milestone M0** — project foundation (quaternion math, time base, shared types, environment check).

## Setup (Windows 11, PowerShell)
Requires [uv](https://docs.astral.sh/uv/). Python 3.12 is pinned in `.python-version`.

```powershell
uv sync
```

## Run lint and tests
```powershell
uv run ruff check .
uv run pytest -q
```

## Check the environment and camera
Prints library versions, installed OpenCV distributions, and the camera frame rate **measured** from
`perf_counter_ns` timestamps (alongside what the driver reports).

```powershell
uv run python scripts/check_env.py --seconds 5
# options: --camera 0 --seconds 5 --width 1280 --height 720 --fps 60
```

## Camera probe
```powershell
uv run python scripts/camera_probe.py --camera 0   # measured fps, brightness, duplicates per setting
```

Tests backend × resolution × codec × exposure and suggests the fastest usable setting for `configs/camera.yaml`.
Re-run it when the lighting changes. It re-enables auto-exposure when it finishes.

## Record a session (M1)
```powershell
uv run python scripts/download_models.py                       # once: PoseLandmarker lite/full/heavy + SHA-256
uv run python scripts/record_session.py --athlete a01 --session live01 --camera 0 --preview --seconds 30
uv run python scripts/record_session.py --athlete a01 --session phone01 --video D:\clips\smash.mp4
uv run python scripts/benchmark_pose.py --video D:\clips\smash.mp4   # measured inference ms per variant
```
Camera settings live in `configs/camera.yaml`. Sessions are written to
`data/sessions/<YYYY-MM-DD>_<session>_<athlete>/` (never overwritten). Session and athlete names may contain
letters, digits and `-` only. Press `q`/Esc in the preview (or Ctrl+C) to stop; files are finalised either way.

## Joint angles (M2)
```powershell
uv run python scripts/check_axes.py                                        # live: confirm camera axis mapping
uv run python scripts/compute_joints.py --session data\sessions\<folder>   # -> motion\joints.parquet + plots
```
Stand far enough from the camera that **shoulders, hips and the right arm** are visible: shoulder angles need
the hips. Filter and derivative parameters are in `configs/joints.yaml`.

## Reusable components

The following modules are useful independently of the badminton application:

- `ekagrata/core/quat.py`: vectorised quaternion normalisation, composition, frame-relative rotations,
  matrix/rotation-vector conversion, SLERP and swing–twist decomposition. Quaternions use `[w, x, y, z]`.
- `ekagrata/core/timebase.py`: monotonic host timestamps, uint32 timer-counter unwrapping (useful for
  ESP32 `micros()` counters), and nanosecond-to-second conversion.
- `ekagrata/kinematics/angles.py`: segment-frame construction and joint-angle calculations from camera
  landmarks or segment quaternions. The camera path explicitly marks unobservable degrees of freedom.

These utilities can support other multi-sensor motion-capture systems. They do not, by themselves, implement
camera/IMU clock synchronisation or sensor fusion; those require calibrated input and additional pipeline work.

## Synthetic demo

A deterministic, two-second synthetic example can be generated without a camera, wearable hardware or model
download. It writes example IMU quaternions, a small set of illustrative landmark coordinates, and an output plot:

```powershell
uv run python examples/synthetic_demo.py
```

Generated files are placed in `examples/sample_session/` and `docs/synthetic_joint_angles.svg`. The data is
simulated for demonstration and testing only; it is not a real athlete recording and is not a full recorder
session accepted by `scripts/compute_joints.py`.

![Synthetic joint-angle output](docs/synthetic_joint_angles.svg)

## Layout
```
ekagrata/core/       quat.py, timebase.py, types.py, config.py
ekagrata/io/         camera.py, session.py
ekagrata/sources/    pose.py
ekagrata/vision/     pose_landmarker.py, landmark_map.py
ekagrata/kinematics/ angles.py
ekagrata/analysis/   filters.py, derivatives.py
configs/ scripts/ tests/ docs/ examples/
data/sessions/       raw recordings (gitignored, append-only)
models/              model files (gitignored)
```

See [docs/conventions.md](docs/conventions.md) for units, quaternion, frame and time conventions.

## License

EKAGRATA is licensed under the [MIT License](LICENSE).
