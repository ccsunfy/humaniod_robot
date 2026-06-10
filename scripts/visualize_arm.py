#!/usr/bin/env python3
"""Launch an interactive MuJoCo viewer for the robot arm."""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "models" / "robot_arm.xml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL,
        help="Path to the MJCF model file.",
    )
    parser.add_argument(
        "--mode",
        choices=("demo", "home"),
        default="demo",
        help="Use a moving demo trajectory or hold a home pose.",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=0.0,
        help="Viewer duration in seconds. Use 0 to run until the window closes.",
    )
    return parser.parse_args()


def load_mujoco():
    try:
        import mujoco
        import mujoco.viewer
    except ModuleNotFoundError as exc:
        print("MuJoCo viewer dependencies are missing.", file=sys.stderr)
        print("Install with: python -m pip install -r requirements.txt", file=sys.stderr)
        raise SystemExit(1) from exc
    return mujoco


def home_ctrl() -> np.ndarray:
    return np.array(
        [
            0.0,
            -0.52,
            1.05,
            0.0,
            -0.55,
            0.0,
            0.026,
            -0.026,
        ],
        dtype=float,
    )


def demo_ctrl(t: float) -> np.ndarray:
    ctrl = home_ctrl()
    ctrl[0] = 0.65 * math.sin(0.45 * t)
    ctrl[1] = -0.58 + 0.25 * math.sin(0.62 * t + 0.4)
    ctrl[2] = 1.03 + 0.35 * math.sin(0.50 * t + 1.1)
    ctrl[3] = 0.55 * math.sin(0.90 * t)
    ctrl[4] = -0.55 + 0.25 * math.sin(0.70 * t + 2.0)
    ctrl[5] = 0.70 * math.sin(0.75 * t + 0.6)

    width = 0.016 + 0.014 * (0.5 + 0.5 * math.sin(1.2 * t))
    ctrl[6] = width
    ctrl[7] = -width
    return ctrl


def update_target_marker(model, data, mujoco, t: float) -> None:
    if model.nmocap < 1:
        return
    data.mocap_pos[0] = np.array(
        [
            0.48 + 0.12 * math.sin(0.35 * t),
            -0.20 + 0.10 * math.cos(0.48 * t),
            0.62 + 0.08 * math.sin(0.55 * t + 0.5),
        ],
        dtype=float,
    )
    data.mocap_quat[0] = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)


def configure_camera(viewer) -> None:
    viewer.cam.azimuth = 137
    viewer.cam.elevation = -22
    viewer.cam.distance = 1.75
    viewer.cam.lookat[:] = np.array([0.05, 0.0, 0.48])


def main() -> int:
    args = parse_args()
    model_path = args.model.expanduser().resolve()
    if not model_path.exists():
        print(f"Model file not found: {model_path}", file=sys.stderr)
        return 1

    mujoco = load_mujoco()
    model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)
    data.ctrl[:] = home_ctrl()
    mujoco.mj_forward(model, data)

    try:
        with mujoco.viewer.launch_passive(model, data) as viewer:
            configure_camera(viewer)
            start_wall = time.time()
            while viewer.is_running():
                wall_elapsed = time.time() - start_wall
                if args.duration > 0 and wall_elapsed >= args.duration:
                    break

                if args.mode == "demo":
                    data.ctrl[:] = demo_ctrl(data.time)
                    update_target_marker(model, data, mujoco, data.time)
                else:
                    data.ctrl[:] = home_ctrl()

                step_start = time.time()
                mujoco.mj_step(model, data)
                viewer.sync()

                sleep_time = model.opt.timestep - (time.time() - step_start)
                if sleep_time > 0:
                    time.sleep(sleep_time)
    except Exception as exc:
        print("Failed to launch the MuJoCo viewer.", file=sys.stderr)
        print("If this is a headless machine, run render_snapshot.py instead.", file=sys.stderr)
        print(f"Original error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
