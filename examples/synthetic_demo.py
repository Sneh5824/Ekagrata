"""Generate a two-second synthetic IMU + landmark example and joint-angle plot.

Run from the repository root:
    uv run python examples/synthetic_demo.py

All generated measurements are simulated; they are not athlete data.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ekagrata.core import quat
from ekagrata.kinematics.angles import joint_angles_from_quats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "examples" / "sample_session"
PLOT = ROOT / "docs" / "synthetic_joint_angles.svg"


def axis_rotation(axis: np.ndarray, angle: np.ndarray) -> np.ndarray:
    return quat.from_rotvec(np.asarray(angle)[:, None] * np.asarray(axis, dtype=float))


def main() -> None:
    t = np.linspace(0.0, 2.0, 61)  # 30 Hz, two seconds
    plane = 0.35 + 0.25 * np.sin(np.pi * t)
    elev = 0.85 + 0.45 * (0.5 - 0.5 * np.cos(np.pi * t))
    shoulder_rot = 0.15 * np.sin(np.pi * t)
    elbow_flex = 0.35 + 0.55 * (0.5 - 0.5 * np.cos(np.pi * t))
    wrist_flex = 0.12 * np.sin(np.pi * t)
    wrist_dev = 0.08 * np.sin(2.0 * np.pi * t)

    q_torso = np.tile([1.0, 0.0, 0.0, 0.0], (len(t), 1))
    q_torso_upper = quat.multiply(
        quat.multiply(axis_rotation(np.array([0, 1, 0]), plane),
                      axis_rotation(np.array([1, 0, 0]), -elev)),
        axis_rotation(np.array([0, 1, 0]), shoulder_rot),
    )
    q_upper = quat.multiply(q_torso, q_torso_upper)
    q_upper_forearm = axis_rotation(np.array([0, 0, 1]), elbow_flex)
    q_forearm = quat.multiply(q_upper, q_upper_forearm)
    q_forearm_hand = quat.multiply(
        axis_rotation(np.array([0, 0, 1]), wrist_flex),
        axis_rotation(np.array([1, 0, 0]), wrist_dev),
    )
    q_hand = quat.multiply(q_forearm, q_forearm_hand)

    segments = {
        "torso": q_torso,
        "upper_arm": q_upper,
        "forearm": q_forearm,
        "hand": q_hand,
    }
    imu = {"t_s": t}
    for segment, values in segments.items():
        for component, column in zip("wxyz", values.T, strict=True):
            imu[f"q_{segment}_{component}"] = column
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(imu).to_csv(OUT / "imu_quaternions.csv", index=False, float_format="%.8f")

    # A deliberately small landmark subset for inspection/visualisation, not the full
    # 33-landmark recorder schema consumed by compute_joints.py.
    landmark_rows = []
    for i, ts in enumerate(t):
        bend = 0.35 + 0.45 * (0.5 - 0.5 * np.cos(np.pi * ts))
        elbow = np.array([0.20 + 0.30 * np.sin(bend), 1.45 - 0.30 * np.cos(bend), 0.03])
        wrist = elbow + np.array([0.22 + 0.08 * np.sin(np.pi * ts), -0.28, 0.02])
        row = {"t_s": ts}
        for name, point in {
            "right_shoulder": np.array([0.20, 1.45, 0.0]),
            "right_elbow": elbow,
            "right_wrist": wrist,
            "right_index": wrist + np.array([0.10, 0.04, 0.0]),
            "right_pinky": wrist + np.array([0.06, -0.02, 0.0]),
            "left_shoulder": np.array([-0.20, 1.45, 0.0]),
            "left_hip": np.array([-0.15, 0.90, 0.0]),
            "right_hip": np.array([0.15, 0.90, 0.0]),
        }.items():
            for axis, value in zip("xyz", point, strict=True):
                row[f"{name}_{axis}"] = value
        landmark_rows.append(row)
    pd.DataFrame(landmark_rows).to_csv(OUT / "landmarks_subset.csv", index=False, float_format="%.8f")

    q_world = {
        "torso": q_torso,
        "upper_arm": q_upper,
        "forearm": q_forearm,
        "hand": q_hand,
    }
    angles = joint_angles_from_quats(q_world)
    angles.insert(0, "t_s", t)
    angles.to_csv(OUT / "joint_angles.csv", index=False, float_format="%.8f")

    plot_names = ["shoulder_elev", "shoulder_plane", "elbow_flex", "wrist_flex", "wrist_dev"]
    fig, axes = plt.subplots(len(plot_names), 1, figsize=(8, 8), sharex=True)
    for ax, name in zip(axes, plot_names, strict=True):
        ax.plot(t, np.rad2deg(angles[name]), linewidth=1.5)
        ax.set_ylabel(f"{name} (deg)")
        ax.grid(alpha=0.25)
    axes[-1].set_xlabel("Time (s)")
    fig.suptitle("Synthetic joint-angle example — not measured athlete data")
    fig.tight_layout()
    PLOT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(PLOT, format="svg")
    plt.close(fig)
    print(f"Wrote {OUT / 'imu_quaternions.csv'}")
    print(f"Wrote {OUT / 'landmarks_subset.csv'}")
    print(f"Wrote {OUT / 'joint_angles.csv'}")
    print(f"Wrote {PLOT}")


if __name__ == "__main__":
    main()
