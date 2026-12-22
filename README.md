<div align="center">

# EKAGRATA

### Athlete Digital Twin & Motion Capture for Badminton Biomechanics

[![CI](https://github.com/Sneh5824/Ekagrata/actions/workflows/ci.yml/badge.svg)](https://github.com/Sneh5824/Ekagrata/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![uv](https://img.shields.io//badge/managed%20with-uv-de5fe9.svg)](https://docs.astral.sh/uv/)

**EKAGRATA** is a research and engineering project exploring an athlete digital twin for badminton smash
biomechanics. The intended system combines camera-based pose estimation with wearable inertial sensors to
study upper-limb motion, estimate joint kinematics and build a virtual representation of an athlete's movement.

</div>

> **Project status: M2 — Joint kinematics and signal processing implemented; real-data acceptance pending.**
> M0 foundation and M1 camera + MediaPipe recording are implemented. M2 includes landmark mapping, joint-angle
> calculations, filtering and derivatives; its final acceptance still requires user-side camera/framing checks
> and swing recordings. An out-of-order M5-preview Blender live-shadow path is also implemented, but its camera
> geometry and visual acceptance remain open. Wearable IMU acquisition, camera–IMU synchronisation/fusion and
> the complete athlete digital twin are not yet complete.

---

## At a glance

| Area | Current / planned approach |
|---|---|
| Camera pose | MediaPipe Pose Landmarker (implemented) |
| Camera acquisition | Live/video capture and session recording (implemented) |
| Kinematics | Landmark mapping, joint angles and signal processing (implemented; M2 acceptance pending) |
| Live visualisation | Blender UDP motion-shadow preview (built; visual acceptance pending) |
| Wearable sensing | 3 × BNO055 with ESP32 (planned) |
| Sensor transport and fusion | ESP-NOW, time alignment and fusion (planned) |
| Core language | Python 3.12 |
| Numerical stack | NumPy, SciPy, pandas |
| Data format | CSV + Parquet |
| Quality checks | Ruff + pytest + GitHub Actions |
| License | MIT |

## Target architecture

The diagram shows the target end-to-end data path. Camera capture, MediaPipe pose estimation, joint kinematics
and a Blender preview path already exist in the repository. Wearable IMU acquisition, cross-sensor synchronisation,
fusion and the complete digital-twin pipeline remain planned work. See the milestone status below.

```mermaid
flowchart TB
    subgraph INPUTS["Sensing layer"]
        CAM["Camera / video"]
        IMU1["BNO055 + ESP32<br/>Hand"]
        IMU2["BNO055 + ESP32<br/>Forearm"]
        IMU3["BNO055 + ESP32<br/>Upper arm"]
    end

    subgraph ACQ["Acquisition layer"]
        MP["MediaPipe Pose<br/>33 body landmarks"]
        RX["ESP-NOW receiver<br/>timestamped IMU packets"]
        SYNC["Timebase &<br/>camera–IMU alignment"]
    end

    subgraph CORE["Processing layer"]
        CLEAN["Validation & filtering"]
        FUSION["Sensor fusion<br/>(planned)"]
        KIN["Joint kinematics<br/>angles, velocity, acceleration"]
    end

    subgraph TWIN["Digital-twin layer"]
        MODEL["Athlete segment model"]
        VIZ["3D motion visualisation"]
        ANALYSIS["Biomechanics analysis<br/>smash motion metrics"]
    end

    CAM --> MP
    IMU1 --> RX
    IMU2 --> RX
    IMU3 --> RX
    MP --> SYNC
    RX --> SYNC
    SYNC --> CLEAN
    CLEAN --> FUSION
    FUSION --> KIN
    KIN --> MODEL
    MODEL --> VIZ
    MODEL --> ANALYSIS
```

### Processing flow

1. **Capture:** acquire video frames and wearable IMU measurements.
2. **Timestamp:** retain source timestamps and align camera and sensor timebases.
3. **Estimate pose:** extract body landmarks from the camera stream.
4. **Fuse motion:** combine camera observations and IMU orientation estimates (planned).
5. **Compute kinematics:** calculate segment orientations, joint angles and derivatives.
6. **Represent and analyse:** drive the athlete model and inspect motion metrics.

## Sample output

The repository includes a deterministic two-second synthetic example. The plot below is generated from
simulated joint-angle signals; it is **not** a measured badminton smash or a validated biomechanical result.

<div align="center">

![Synthetic joint-angle preview](docs/synthetic_joint_angles.svg)

<sub>Illustrative signals at 30 Hz over two seconds. Synthetic data only.</sub>

</div>

### Run the demo

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run python examples/synthetic_demo.py
```

The script writes:

- `examples/sample_session/imu_quaternions.csv` — scalar-first quaternion samples for torso, upper arm,
  forearm and hand.
- `examples/sample_session/landmarks_subset.csv` — a small illustrative landmark subset, not the full
  33-landmark recorder schema.
- `examples/sample_session/joint_angles.csv` — generated joint-angle output.
- `docs/synthetic_joint_angles.svg` — the plot shown above.

The synthetic sample is not a real athlete recording and is not a complete session accepted by
`scripts/compute_joints.py`.

## Quick start

### 1. Install

```bash
uv sync
```

### 2. Run quality checks

```bash
uv run ruff check .
uv run pytest -q
```

### 3. Check the environment and camera

```bash
uv run python scripts/check_env.py --seconds 5
```

Optional camera parameters include `--camera 0`, `--width 1280`, `--height 720` and `--fps 60`.
The environment check reports frame rate measured from `perf_counter_ns` timestamps alongside the camera
driver's reported value.

### 4. Probe camera settings

```bash
uv run python scripts/camera_probe.py --camera 0
```

The probe tests backend, resolution, codec and exposure combinations and helps identify a usable setting
for `configs/camera.yaml`. Re-run when lighting conditions change.

## Milestones

| Milestone | Scope | Status |
|---|---|---|
| M0 | Project foundation: quaternion math, timebase, shared types and environment checks | **Done** |
| M1 | Camera capture, MediaPipe recording and session files | **Done** (phone-video acceptance waived) |
| M2 | Landmark mapping, joint angles, filtering and derivatives | **Implemented; user-side acceptance pending** |
| M5-preview | Blender live-shadow preview and side-by-side view | **Built; camera geometry/visual acceptance pending** |
| M3–M5 | Segmentation, kinematic model and full Blender twin | Planned / not yet accepted |
| M6–M14 | IMU protocol/fusion, simulation, optimisation, ROS 2, firmware, ML and experiments | Planned |

Milestone labels describe project scope, not a claim that every listed capability is complete. Update this table
as features are implemented and verified.

## Reusable Python components

These modules are designed to be useful beyond the badminton application:

- **`ekagrata/core/quat.py`** — vectorised quaternion normalisation, composition, frame-relative rotations,
  matrix/rotation-vector conversion, SLERP and swing–twist decomposition. Convention: `[w, x, y, z]`.
- **`ekagrata/core/timebase.py`** — monotonic host timestamps, uint32 timer-counter unwrapping (useful for
  ESP32 `micros()` counters) and nanosecond-to-second conversion.
- **`ekagrata/kinematics/angles.py`** — segment-frame construction and joint-angle calculations from camera
  landmarks or segment quaternions. The camera path marks unobservable degrees of freedom.

These utilities can support other multi-sensor motion-capture systems. They do not independently provide
camera/IMU clock synchronisation or sensor fusion; those require calibrated inputs and additional pipeline work.

## Repository structure

```
ekagrata/
├── core/          # Quaternion math, timebase, shared types and configuration
├── io/            # Camera and session I/O
├── sources/       # Camera/video sources
├── vision/        # Pose estimation and landmark mapping
├── kinematics/    # Joint-angle and segment-frame calculations
└── analysis/      # Filtering and signal derivatives
configs/           # Camera and joint configuration
scripts/           # Environment, capture and analysis entry points
tests/             # Automated tests
examples/          # Synthetic demo and sample data
docs/              # Conventions and sample output
data/sessions/     # Local raw recordings (gitignored)
models/            # Local model files (gitignored)
```

See [docs/conventions.md](docs/conventions.md) for units, quaternion ordering, coordinate frames and time
conventions.

## Data and Git hygiene

Raw athlete recordings, video files, generated Parquet data, model binaries and Blender binary assets should
not be committed to normal Git history. Keep private or large assets local, use the existing ignore rules,
and use an appropriate release or external storage for distributable large files.

Synthetic examples must be labelled as synthetic. Do not publish identifying athlete data without permission.

## Contributing

Contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for development setup, test commands and
guidance for extending IMU drivers, time alignment and joint-angle calculations.

## License

EKAGRATA is released under the [MIT License](LICENSE).
