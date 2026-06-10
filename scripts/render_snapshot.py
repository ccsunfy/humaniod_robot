#!/usr/bin/env python3
"""Render the MuJoCo robot arm to a PNG image."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "models" / "robot_arm.xml"
DEFAULT_OUTPUT = ROOT / "arm_snapshot.png"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL,
        help="Path to the MJCF model file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Output PNG path.",
    )
    parser.add_argument("--width", type=int, default=1280, help="Image width.")
    parser.add_argument("--height", type=int, default=900, help="Image height.")
    parser.add_argument("--steps", type=int, default=400, help="Simulation steps before rendering.")
    parser.add_argument(
        "--camera",
        default="overview",
        help="Camera name. Use 'auto' to use the first fixed camera or the free camera.",
    )
    return parser.parse_args()


def load_mujoco():
    try:
        import mujoco
    except ModuleNotFoundError as exc:
        print("MuJoCo Python package is missing.", file=sys.stderr)
        print("Install with: python -m pip install -r requirements.txt", file=sys.stderr)
        raise SystemExit(1) from exc
    return mujoco


def install_mujoco_unraisable_filter() -> None:
    original_hook = sys.unraisablehook

    def hook(unraisable) -> None:
        is_glcontext_cleanup = "GLContext.__del__" in repr(unraisable.object)
        is_partial_init_error = isinstance(unraisable.exc_value, AttributeError)
        if is_glcontext_cleanup and is_partial_init_error:
            return
        original_hook(unraisable)

    sys.unraisablehook = hook


def main() -> int:
    args = parse_args()
    model_path = args.model.expanduser().resolve()
    output_path = args.output.expanduser().resolve()
    if not model_path.exists():
        print(f"Model file not found: {model_path}", file=sys.stderr)
        return 1

    mujoco = load_mujoco()
    install_mujoco_unraisable_filter()
    model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)
    if model.nu == 8:
        data.ctrl[:] = np.array([0.35, -0.62, 1.15, 0.25, -0.62, 0.35, 0.024, -0.024])
    elif model.nu > 0:
        data.ctrl[:] = 0.0
        for actuator_id in range(model.nu):
            ctrl_min, ctrl_max = model.actuator_ctrlrange[actuator_id]
            if np.isfinite(ctrl_min) and np.isfinite(ctrl_max):
                data.ctrl[actuator_id] = 0.5 * (ctrl_min + ctrl_max)

    for _ in range(max(args.steps, 0)):
        mujoco.mj_step(model, data)
    if args.steps <= 0:
        mujoco.mj_forward(model, data)

    try:
        renderer = mujoco.Renderer(model, height=args.height, width=args.width)
        camera = args.camera
        if camera == "auto":
            camera = None
        elif mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera) < 0:
            camera = None
        if camera is None:
            renderer.update_scene(data)
        else:
            renderer.update_scene(data, camera=camera)
        pixels = renderer.render()
        renderer.close()
    except Exception as exc:
        backend = os.environ.get("MUJOCO_GL", "glfw")
        print("Failed to create a MuJoCo rendering context.", file=sys.stderr)
        print(f"Current MUJOCO_GL backend: {backend}", file=sys.stderr)
        print("For headless rendering, try: export MUJOCO_GL=egl", file=sys.stderr)
        print("If EGL is unavailable, try: export MUJOCO_GL=osmesa", file=sys.stderr)
        print("For interactive rendering, run inside a valid desktop session.", file=sys.stderr)
        print(f"Original error: {exc}", file=sys.stderr)
        return 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pixels).save(output_path)
    print(f"Saved snapshot: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
