#!/usr/bin/env python3
"""Visualize the generated AgiBot Genie G2 MuJoCo model."""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "models" / "agibot_g2_collision.xml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--duration", type=float, default=0.0)
    parser.add_argument("--static", action="store_true", help="Hold the default pose.")
    return parser.parse_args()


def load_mujoco():
    try:
        import mujoco
        import mujoco.viewer
    except ModuleNotFoundError as exc:
        print("MuJoCo is not installed. Try: conda run -n openpi python scripts/visualize_agibot_g2.py", file=sys.stderr)
        raise SystemExit(1) from exc
    return mujoco


def configure_camera(viewer) -> None:
    viewer.cam.azimuth = 132
    viewer.cam.elevation = -18
    viewer.cam.distance = 3.4
    viewer.cam.lookat[:] = np.array([0.0, 0.0, 0.75])


def set_demo_pose(model, data, t: float) -> None:
    if model.nu == 0:
        return
    data.ctrl[:] = 0.0
    for actuator_id in range(model.nu):
        joint_id = model.actuator_trnid[actuator_id, 0]
        if joint_id < 0:
            continue
        name = model.joint(joint_id).name.lower()
        ctrl_min, ctrl_max = model.actuator_ctrlrange[actuator_id]
        center = 0.5 * (ctrl_min + ctrl_max)
        amplitude = min(0.25 * (ctrl_max - ctrl_min), 0.35)
        if any(key in name for key in ("arm", "elbow", "wrist", "head", "waist")):
            data.ctrl[actuator_id] = center + amplitude * math.sin(0.45 * t + actuator_id * 0.27)
        else:
            data.ctrl[actuator_id] = center


def main() -> int:
    args = parse_args()
    model_path = args.model.expanduser().resolve()
    if not model_path.exists():
        print(f"Model file not found: {model_path}", file=sys.stderr)
        print("Generate it first with: python scripts/convert_agibot_g2_urdf_to_mjcf.py", file=sys.stderr)
        return 1

    mujoco = load_mujoco()
    model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    try:
        with mujoco.viewer.launch_passive(model, data) as viewer:
            configure_camera(viewer)
            start = time.time()
            while viewer.is_running():
                elapsed = time.time() - start
                if args.duration > 0 and elapsed >= args.duration:
                    break
                if not args.static:
                    set_demo_pose(model, data, data.time)
                step_start = time.time()
                mujoco.mj_step(model, data)
                viewer.sync()
                sleep_time = model.opt.timestep - (time.time() - step_start)
                if sleep_time > 0:
                    time.sleep(sleep_time)
    except Exception as exc:
        print("Failed to launch MuJoCo viewer.", file=sys.stderr)
        print("Run this inside a valid desktop/X11 session.", file=sys.stderr)
        print(f"Original error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
