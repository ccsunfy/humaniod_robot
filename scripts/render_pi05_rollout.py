#!/usr/bin/env python3
"""Render a saved pi0.5-DROID action chunk rollout in the Franka MuJoCo scene."""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from pi05_mujoco_bridge_demo import (
    DEFAULT_FRANKA_MODEL,
    apply_droid_actions_to_model,
    install_mujoco_unraisable_filter,
    load_mujoco,
    render_image,
    set_initial_pose,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ACTIONS = ROOT / "franka_pi05_real_action_chunk.npy"
DEFAULT_OUTPUT = ROOT / "franka_pi05_real_rollout.gif"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_FRANKA_MODEL, help="Path to the MuJoCo XML model.")
    parser.add_argument("--actions", type=Path, default=DEFAULT_ACTIONS, help="Saved pi0.5 action chunk .npy.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output GIF path.")
    parser.add_argument("--camera", default="overview", help="Fixed camera name, or 'auto'.")
    parser.add_argument("--image-size", type=int, default=512, help="Square frame size.")
    parser.add_argument("--fps", type=float, default=8.0, help="Output GIF frame rate.")
    parser.add_argument("--control-hz", type=float, default=15.0, help="DROID control frequency used by the adapter.")
    parser.add_argument("--joint-velocity-scale", type=float, default=0.35, help="Joint velocity integration scale.")
    parser.add_argument("--steps-per-action", type=int, default=16, help="MuJoCo steps for each action.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    model_path = args.model.expanduser().resolve()
    actions_path = args.actions.expanduser().resolve()
    output_path = args.output.expanduser().resolve()
    actions = np.load(actions_path).astype(np.float32)
    if actions.ndim != 2 or actions.shape[1] != 8:
        raise ValueError(f"Expected actions with shape [T, 8], got {actions.shape}")

    mujoco = load_mujoco()
    install_mujoco_unraisable_filter()
    model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)
    set_initial_pose(model, data, mujoco)

    rollout_args = SimpleNamespace(
        control_hz=args.control_hz,
        joint_velocity_scale=args.joint_velocity_scale,
        steps_per_action=args.steps_per_action,
    )
    frames = [Image.fromarray(render_image(model, data, mujoco, args.camera, args.image_size))]
    for action in actions:
        apply_droid_actions_to_model(model, data, mujoco, action[None, :], rollout_args)
        frames.append(Image.fromarray(render_image(model, data, mujoco, args.camera, args.image_size)))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    duration_ms = max(int(1000.0 / args.fps), 1)
    frames[0].save(output_path, save_all=True, append_images=frames[1:], duration=duration_ms, loop=0)
    print(f"Saved rollout GIF: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
