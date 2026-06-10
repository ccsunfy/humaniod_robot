#!/usr/bin/env python3
"""Visualize the official Unitree G1 29-DoF MuJoCo model."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "third_party" / "unitree_mujoco" / "g1" / "scene_29dof.xml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--duration", type=float, default=0.0)
    parser.add_argument(
        "--simulate",
        action="store_true",
        help="Step physics. Without a balance controller the humanoid can fall.",
    )
    return parser.parse_args()


def load_mujoco():
    try:
        import mujoco
        import mujoco.viewer
    except ModuleNotFoundError as exc:
        print("MuJoCo is not installed. Try: conda run -n openpi python scripts/visualize_unitree_g1.py", file=sys.stderr)
        raise SystemExit(1) from exc
    return mujoco


def configure_camera(viewer) -> None:
    viewer.cam.azimuth = 145
    viewer.cam.elevation = -12
    viewer.cam.distance = 2.9
    viewer.cam.lookat[:] = np.array([0.0, 0.0, 0.82])


def main() -> int:
    args = parse_args()
    model_path = args.model.expanduser().resolve()
    if not model_path.exists():
        print(f"Model file not found: {model_path}", file=sys.stderr)
        return 1

    mujoco = load_mujoco()
    model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)
    if model.nu > 0:
        data.ctrl[:] = 0.0
    mujoco.mj_forward(model, data)

    try:
        with mujoco.viewer.launch_passive(model, data) as viewer:
            configure_camera(viewer)
            start = time.time()
            while viewer.is_running():
                elapsed = time.time() - start
                if args.duration > 0 and elapsed >= args.duration:
                    break
                if args.simulate:
                    mujoco.mj_step(model, data)
                else:
                    mujoco.mj_forward(model, data)
                    time.sleep(0.016)
                viewer.sync()
    except Exception as exc:
        print("Failed to launch MuJoCo viewer.", file=sys.stderr)
        print("Run this inside a valid desktop/X11 session.", file=sys.stderr)
        print(f"Original error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
