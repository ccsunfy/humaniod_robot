#!/usr/bin/env python3
"""Bridge OpenPI pi0.5-DROID policy outputs into a MuJoCo demo model."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FRANKA_MODEL = ROOT / "third_party" / "mujoco_menagerie" / "franka_emika_panda" / "pi05_scene.xml"
DEFAULT_MODEL = DEFAULT_FRANKA_MODEL
CUSTOM_ARM_MODEL = ROOT / "models" / "robot_arm.xml"
DEFAULT_OPENPI_ROOT = Path("/home/suncc/suncc/openpi")
DEFAULT_ACTION_OUTPUT = ROOT / "franka_pi05_action_chunk.npy"
DEFAULT_SUMMARY_OUTPUT = ROOT / "franka_pi05_bridge_summary.json"
DEFAULT_SNAPSHOT = ROOT / "franka_pi05_snapshot.png"

ARM_HOME_CTRL = np.array([0.0, -0.52, 1.05, 0.0, -0.55, 0.0, 0.026, -0.026], dtype=np.float32)
PANDA_HOME_QPOS = np.array([0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853, 0.04, 0.04], dtype=np.float32)
PANDA_HOME_CTRL = np.array([0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853, 255.0], dtype=np.float32)
PANDA_DROID_MEAN_QPOS = np.array(
    [0.01624, 0.26715, -0.01671, -2.02557, -0.03267, 2.34455, 0.08270, 0.04, 0.04],
    dtype=np.float32,
)
PANDA_DROID_MEAN_CTRL = np.array(
    [0.01624, 0.26715, -0.01671, -2.02557, -0.03267, 2.34455, 0.08270, 255.0],
    dtype=np.float32,
)
PANDA_BLOCK_PREGRASP_QPOS = np.array(
    [0.017216, 0.481083, -0.01436, -1.988418, -0.032753, 2.403838, 0.08270, 0.04, 0.04],
    dtype=np.float32,
)
PANDA_BLOCK_PREGRASP_CTRL = np.array(
    [0.017216, 0.481083, -0.01436, -1.988418, -0.032753, 2.403838, 0.08270, 255.0],
    dtype=np.float32,
)

PANDA_JOINTS = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "joint7")
PANDA_FINGER_JOINTS = ("finger_joint1", "finger_joint2")

UNITREE_RIGHT_ARM_JOINTS = (
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)


class CheckpointLoadError(RuntimeError):
    """Raised for checkpoint problems that can be reported without an Orbax stack trace."""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Path to the MuJoCo XML model.")
    parser.add_argument("--camera", default="overview", help="Visualization camera name, or 'auto'.")
    parser.add_argument("--base-camera", default="policy_base", help="External/base camera used for pi0.5 observation.")
    parser.add_argument("--wrist-camera", default="policy_wrist", help="Wrist camera used for pi0.5 observation.")
    parser.add_argument("--prompt", default="pick up the green block", help="Language prompt sent to pi0.5.")
    parser.add_argument("--config", default="pi05_droid", help="OpenPI policy config name.")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Local pi0.5 checkpoint directory.")
    parser.add_argument("--openpi-root", type=Path, default=DEFAULT_OPENPI_ROOT, help="Path to the local openpi repo.")
    parser.add_argument("--mock-policy", action="store_true", help="Use a deterministic fake 15x8 action chunk.")
    parser.add_argument("--horizon", type=int, default=15, help="Mock policy action horizon.")
    parser.add_argument("--num-policy-chunks", type=int, default=1, help="Number of closed-loop policy queries to run.")
    parser.add_argument(
        "--open-loop-actions",
        type=int,
        default=0,
        help="How many actions to execute from each chunk. Use 0 to execute the full returned chunk.",
    )
    parser.add_argument("--control-hz", type=float, default=15.0, help="DROID control frequency used by the adapter.")
    parser.add_argument("--joint-velocity-scale", type=float, default=0.35, help="Scale DROID joint velocities before integration.")
    parser.add_argument(
        "--gripper-action-mode",
        choices=("droid_position", "inverted"),
        default="droid_position",
        help="Map policy gripper action to Panda actuator. droid_position treats high values as open.",
    )
    parser.add_argument("--steps-per-action", type=int, default=16, help="MuJoCo steps for each action in the returned chunk.")
    parser.add_argument("--image-size", type=int, default=224, help="Square RGB observation size.")
    parser.add_argument("--save-observation-prefix", type=Path, default=None, help="Save policy base/wrist RGB inputs with this prefix.")
    parser.add_argument(
        "--initial-pose",
        choices=("panda_home", "droid_mean", "block_pregrasp"),
        default="droid_mean",
        help="Initial Franka pose before policy rollout.",
    )
    parser.add_argument("--output-actions", type=Path, default=DEFAULT_ACTION_OUTPUT, help="Where to save the action chunk .npy.")
    parser.add_argument("--output-summary", type=Path, default=DEFAULT_SUMMARY_OUTPUT, help="Where to save a JSON summary.")
    parser.add_argument("--snapshot", type=Path, default=DEFAULT_SNAPSHOT, help="Where to save a final rollout snapshot.")
    parser.add_argument("--no-snapshot", action="store_true", help="Skip final PNG rendering.")
    parser.add_argument("--output-only", action="store_true", help="Only print/save policy output; do not apply it to MuJoCo.")
    parser.add_argument("--rollout-gif", type=Path, default=None, help="Optional GIF path for the closed-loop rollout.")
    parser.add_argument("--gif-fps", type=float, default=8.0, help="Frame rate for --rollout-gif.")
    parser.add_argument("--gif-frame-stride", type=int, default=1, help="Render every N applied actions into --rollout-gif.")
    parser.add_argument("--success-body", default="pi05_green_block", help="Body name used for lift-success checking.")
    parser.add_argument("--success-height", type=float, default=0.16, help="Success when body center z exceeds this height.")
    parser.add_argument("--no-stop-on-success", action="store_true", help="Keep rolling out after the success height is reached.")
    parser.add_argument(
        "--block-pos",
        type=float,
        nargs=3,
        metavar=("X", "Y", "Z"),
        default=None,
        help="Override the green block freejoint position before rollout.",
    )
    parser.add_argument(
        "--dry-run-schema",
        action="store_true",
        help="Build the MuJoCo DROID observation and validate OpenPI input schema; do not run policy inference.",
    )
    parser.add_argument(
        "--check-checkpoint",
        action="store_true",
        help="Inspect the local checkpoint layout and exit before loading policy weights.",
    )
    parser.add_argument(
        "--debug-policy-load",
        action="store_true",
        help="Re-raise policy-loading exceptions with the full Python stack trace.",
    )
    return parser.parse_args()


def load_mujoco():
    try:
        import mujoco
    except ModuleNotFoundError as exc:
        print("MuJoCo is not installed. Try: conda run -n openpi python scripts/pi05_mujoco_bridge_demo.py", file=sys.stderr)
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


def ensure_openpi_on_path(openpi_root: Path) -> None:
    openpi_src = openpi_root.expanduser().resolve() / "src"
    if openpi_src.exists() and str(openpi_src) not in sys.path:
        sys.path.insert(0, str(openpi_src))


def directory_size(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(file.stat().st_size for file in path.rglob("*") if file.is_file())


def checkpoint_diagnostics(checkpoint: Path) -> dict[str, Any]:
    checkpoint = checkpoint.expanduser().resolve()
    params = checkpoint / "params"
    required = [
        checkpoint / "assets" / "droid" / "norm_stats.json",
        params / "manifest.ocdbt",
        params / "_METADATA",
        params / "_CHECKPOINT_METADATA",
    ]
    incomplete = sorted(
        [str(path.relative_to(checkpoint)) for path in checkpoint.rglob("*.incomplete")]
        + [str(path.relative_to(checkpoint)) for path in checkpoint.rglob("*.lock")]
    )
    params_bytes = directory_size(params)
    total_bytes = directory_size(checkpoint)
    missing = [str(path.relative_to(checkpoint)) for path in required if not path.exists()]
    warnings: list[str] = []
    errors: list[str] = []
    if not checkpoint.exists():
        errors.append(f"checkpoint directory does not exist: {checkpoint}")
    if missing:
        errors.append("missing required checkpoint files: " + ", ".join(missing))
    if incomplete:
        errors.append("checkpoint download has incomplete/lock files")
    if checkpoint.exists() and params_bytes < 1_000_000_000:
        warnings.append(
            "params directory is under 1 GB; pi05_droid is a large OCDBT checkpoint, so this is likely incomplete"
        )

    return {
        "path": str(checkpoint),
        "exists": checkpoint.exists(),
        "format": "hf_local_dir" if (checkpoint / "openpi_config.json").exists() else "openpi_gcs_cache",
        "total_bytes": total_bytes,
        "params_bytes": params_bytes,
        "missing": missing,
        "incomplete_files": incomplete[:20],
        "incomplete_file_count": len(incomplete),
        "warnings": warnings,
        "errors": errors,
        "likely_complete": checkpoint.exists() and not errors and params_bytes >= 1_000_000_000,
    }


def raise_for_bad_checkpoint(checkpoint: Path) -> dict[str, Any]:
    diagnostics = checkpoint_diagnostics(checkpoint)
    if diagnostics["errors"]:
        lines = [
            "Local pi0.5 checkpoint is not ready for inference.",
            *diagnostics["errors"],
        ]
        if diagnostics["incomplete_files"]:
            lines.append("incomplete examples: " + ", ".join(diagnostics["incomplete_files"][:3]))
        if diagnostics["warnings"]:
            lines.extend(diagnostics["warnings"])
        lines.append(
            "Resume download, for example: conda run -n openpi huggingface-cli download "
            "ankile/openpi-pi05-droid-pretrained --local-dir "
            f"{diagnostics['path']} --local-dir-use-symlinks False"
        )
        raise CheckpointLoadError("\n".join(lines))
    return diagnostics


def checkpoint_restore_looks_corrupt(exc: BaseException) -> bool:
    text = str(exc)
    markers = (
        "Truncated Zstd-compressed stream",
        "FAILED_PRECONDITION",
        "OCDBT database",
        "Error reading",
        "Encountered error while reading array index",
    )
    return any(marker in text for marker in markers)


@dataclass
class MockPi05Policy:
    horizon: int

    def infer(self, obs: dict) -> dict:
        del obs
        t = np.linspace(0.0, 1.0, self.horizon, dtype=np.float32)
        actions = np.zeros((self.horizon, 8), dtype=np.float32)
        actions[:, 0] = 0.35 * np.sin(2.0 * np.pi * t)
        actions[:, 1] = -0.25 + 0.18 * np.sin(1.5 * np.pi * t)
        actions[:, 2] = 0.30 * np.cos(1.3 * np.pi * t)
        actions[:, 3] = 0.20 * np.sin(2.6 * np.pi * t)
        actions[:, 4] = -0.18 * np.cos(1.7 * np.pi * t)
        actions[:, 5] = 0.22 * np.sin(1.1 * np.pi * t)
        actions[:, 6] = 0.0
        actions[:, 7] = np.linspace(0.8, 0.25, self.horizon, dtype=np.float32)
        return {"actions": actions, "policy_timing": {"infer_ms": 0.0}, "mock_policy": True}


def create_policy(args: argparse.Namespace):
    if args.mock_policy or args.checkpoint is None:
        return MockPi05Policy(horizon=args.horizon), "mock"

    ensure_openpi_on_path(args.openpi_root)

    from openpi.policies import policy_config
    from openpi.training import config as openpi_config

    checkpoint = args.checkpoint.expanduser().resolve()
    if not checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint directory not found: {checkpoint}")

    train_config = openpi_config.get_config(args.config)
    try:
        policy = policy_config.create_trained_policy(train_config, checkpoint)
    except Exception as exc:
        if args.debug_policy_load or not checkpoint_restore_looks_corrupt(exc):
            raise
        raise CheckpointLoadError(
            "OpenPI failed while restoring checkpoint weights. The local OCDBT files look truncated or corrupt.\n"
            f"checkpoint: {checkpoint}\n"
            "Run with --check-checkpoint for a quick layout check, or resume the checkpoint download."
        ) from exc
    return policy, str(checkpoint)


def set_initial_pose(model, data, mujoco, initial_pose: str = "droid_mean") -> None:
    adapter = model_adapter(model, mujoco)
    if adapter == "franka_panda_droid":
        if initial_pose == "block_pregrasp":
            data.qpos[: PANDA_BLOCK_PREGRASP_QPOS.size] = PANDA_BLOCK_PREGRASP_QPOS
            data.ctrl[:] = PANDA_BLOCK_PREGRASP_CTRL
        elif initial_pose == "droid_mean":
            data.qpos[: PANDA_DROID_MEAN_QPOS.size] = PANDA_DROID_MEAN_QPOS
            data.ctrl[:] = PANDA_DROID_MEAN_CTRL
        else:
            data.qpos[: PANDA_HOME_QPOS.size] = PANDA_HOME_QPOS
            data.ctrl[:] = PANDA_HOME_CTRL
    elif adapter == "six_dof_arm":
        data.ctrl[:] = ARM_HOME_CTRL
    elif model.nu > 0:
        data.ctrl[:] = 0.0
    mujoco.mj_forward(model, data)


def set_freejoint_position(model, data, mujoco, joint_name: str, pos: list[float] | tuple[float, float, float] | None) -> bool:
    if pos is None:
        return False
    joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
    if joint_id < 0:
        return False
    qpos_addr = model.jnt_qposadr[joint_id]
    qvel_addr = model.jnt_dofadr[joint_id]
    data.qpos[qpos_addr : qpos_addr + 3] = np.asarray(pos, dtype=np.float64)
    data.qpos[qpos_addr + 3 : qpos_addr + 7] = np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    data.qvel[qvel_addr : qvel_addr + 6] = 0.0
    mujoco.mj_forward(model, data)
    return True


def synthetic_image(size: int) -> np.ndarray:
    x = np.linspace(0, 1, size, dtype=np.float32)
    y = np.linspace(0, 1, size, dtype=np.float32)
    xx, yy = np.meshgrid(x, y)
    image = np.stack((0.18 + 0.55 * xx, 0.25 + 0.35 * yy, 0.32 + 0.22 * (1.0 - xx)), axis=-1)
    return np.clip(255.0 * image, 0, 255).astype(np.uint8)


def render_image(model, data, mujoco, camera: str, size: int) -> np.ndarray:
    try:
        renderer = mujoco.Renderer(model, height=size, width=size)
        if camera == "auto" or mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera) < 0:
            renderer.update_scene(data)
        else:
            renderer.update_scene(data, camera=camera)
        pixels = renderer.render()
        renderer.close()
        return pixels
    except Exception as exc:
        backend = os.environ.get("MUJOCO_GL", "glfw")
        print(f"Warning: MuJoCo RGB render failed with MUJOCO_GL={backend}; using synthetic image.", file=sys.stderr)
        print(f"Render error: {exc}", file=sys.stderr)
        return synthetic_image(size)


def qpos_for_joint_names(model, data, mujoco, names: tuple[str, ...]) -> np.ndarray | None:
    values: list[float] = []
    for name in names:
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if joint_id < 0:
            return None
        qpos_addr = model.jnt_qposadr[joint_id]
        values.append(float(data.qpos[qpos_addr]))
    return np.asarray(values, dtype=np.float32)


def has_joint_names(model, mujoco, names: tuple[str, ...]) -> bool:
    return all(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) >= 0 for name in names)


def model_adapter(model, mujoco) -> str:
    if model.nu == 8 and has_joint_names(model, mujoco, PANDA_JOINTS + PANDA_FINGER_JOINTS):
        return "franka_panda_droid"
    if model.nu == 8 and model.nq >= 8:
        return "six_dof_arm"
    if has_joint_names(model, mujoco, UNITREE_RIGHT_ARM_JOINTS):
        return "unitree_right_arm_state_only"
    return "zeros_state_fallback"


def droid_state_from_mujoco(model, data, mujoco) -> tuple[np.ndarray, np.ndarray, str]:
    adapter = model_adapter(model, mujoco)
    if adapter == "franka_panda_droid":
        joint_position = qpos_for_joint_names(model, data, mujoco, PANDA_JOINTS)
        finger_qpos = qpos_for_joint_names(model, data, mujoco, PANDA_FINGER_JOINTS)
        assert joint_position is not None
        assert finger_qpos is not None
        opening = float(np.clip(np.mean(finger_qpos) / 0.04, 0.0, 1.0))
        return joint_position, np.asarray([opening], dtype=np.float32), adapter

    if adapter == "six_dof_arm":
        joint_position = np.zeros(7, dtype=np.float32)
        joint_position[:6] = data.qpos[:6].astype(np.float32)
        opening = float(np.clip((data.qpos[6] - data.qpos[7]) / 0.08, 0.0, 1.0))
        return joint_position, np.asarray([opening], dtype=np.float32), adapter

    if adapter == "unitree_right_arm_state_only":
        unitree_arm = qpos_for_joint_names(model, data, mujoco, UNITREE_RIGHT_ARM_JOINTS)
        assert unitree_arm is not None
        return unitree_arm, np.asarray([0.0], dtype=np.float32), adapter

    return np.zeros(7, dtype=np.float32), np.asarray([0.0], dtype=np.float32), adapter


def make_droid_observation(model, data, mujoco, args: argparse.Namespace) -> tuple[dict, str]:
    base_image = render_image(model, data, mujoco, args.base_camera, args.image_size)
    wrist_image = render_image(model, data, mujoco, args.wrist_camera, args.image_size)
    joint_position, gripper_position, state_source = droid_state_from_mujoco(model, data, mujoco)
    return (
        {
            "observation/exterior_image_1_left": base_image,
            "observation/wrist_image_left": wrist_image,
            "observation/joint_position": joint_position,
            "observation/gripper_position": gripper_position,
            "prompt": args.prompt,
        },
        state_source,
    )


def validate_openpi_schema(obs: dict, args: argparse.Namespace) -> dict[str, Any]:
    ensure_openpi_on_path(args.openpi_root)
    from openpi.policies import droid_policy
    from openpi.training import config as openpi_config

    train_config = openpi_config.get_config(args.config)
    transformed = droid_policy.DroidInputs(model_type=train_config.model.model_type)(obs)
    return {
        "config": args.config,
        "model_type": train_config.model.model_type.value,
        "state_shape": list(np.asarray(transformed["state"]).shape),
        "state_dtype": str(np.asarray(transformed["state"]).dtype),
        "image_shapes": {key: list(np.asarray(value).shape) for key, value in transformed["image"].items()},
        "image_dtypes": {key: str(np.asarray(value).dtype) for key, value in transformed["image"].items()},
        "image_masks": {key: bool(value) for key, value in transformed["image_mask"].items()},
        "has_prompt": "prompt" in transformed,
    }


def save_policy_observation_images(obs: dict, prefix: Path | None) -> dict[str, str] | None:
    if prefix is None:
        return None
    output_prefix = prefix.expanduser().resolve()
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    outputs = {
        "base": output_prefix.with_name(output_prefix.name + "_base.png"),
        "wrist": output_prefix.with_name(output_prefix.name + "_wrist.png"),
    }
    Image.fromarray(np.asarray(obs["observation/exterior_image_1_left"], dtype=np.uint8)).save(outputs["base"])
    Image.fromarray(np.asarray(obs["observation/wrist_image_left"], dtype=np.uint8)).save(outputs["wrist"])
    return {key: str(value) for key, value in outputs.items()}


def clip_ctrl(model, ctrl: np.ndarray) -> np.ndarray:
    clipped = ctrl.copy()
    for actuator_id in range(model.nu):
        low, high = model.actuator_ctrlrange[actuator_id]
        if np.isfinite(low) and np.isfinite(high):
            clipped[actuator_id] = np.clip(clipped[actuator_id], low, high)
    return clipped


def apply_droid_actions_to_model(model, data, mujoco, actions: np.ndarray, args: argparse.Namespace) -> int:
    adapter = model_adapter(model, mujoco)
    if adapter not in {"franka_panda_droid", "six_dof_arm"}:
        return 0

    applied = 0
    ctrl = data.ctrl.copy()
    dt = 1.0 / args.control_hz
    for action in actions:
        if adapter == "franka_panda_droid":
            ctrl[:7] += np.clip(action[:7], -1.0, 1.0) * args.joint_velocity_scale * dt
            gripper_open = float(action[7] > 0.5)
            if getattr(args, "gripper_action_mode", "droid_position") == "inverted":
                gripper_open = 1.0 - gripper_open
            ctrl[7] = 255.0 if gripper_open else 0.0
        else:
            ctrl[:6] += action[:6] * args.joint_velocity_scale * dt
            gripper_opening = float(np.clip(action[7], 0.0, 1.0))
            ctrl[6] = 0.04 * gripper_opening
            ctrl[7] = -0.04 * gripper_opening
        data.ctrl[:] = clip_ctrl(model, ctrl)
        for _ in range(max(args.steps_per_action, 1)):
            mujoco.mj_step(model, data)
        ctrl = data.ctrl.copy()
        applied += 1
    return applied


def body_height(model, data, mujoco, body_name: str) -> float | None:
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if body_id < 0:
        return None
    return float(data.xpos[body_id, 2])


def make_success_summary(model, data, mujoco, args: argparse.Namespace) -> dict[str, Any]:
    height = body_height(model, data, mujoco, args.success_body)
    return {
        "body": args.success_body,
        "height": height,
        "height_threshold": float(args.success_height),
        "success": bool(height is not None and height >= args.success_height),
    }


def save_rollout_gif(frames: list[np.ndarray], path: Path, fps: float) -> str | None:
    if not frames:
        return None
    output = path.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    pil_frames = [Image.fromarray(frame) for frame in frames]
    duration_ms = max(int(1000.0 / max(fps, 1e-6)), 1)
    pil_frames[0].save(output, save_all=True, append_images=pil_frames[1:], duration=duration_ms, loop=0)
    return str(output)


def current_droid_state_summary(model, data, mujoco) -> dict[str, Any]:
    joint_position, gripper_position, adapter = droid_state_from_mujoco(model, data, mujoco)
    return {
        "adapter": adapter,
        "joint_position": joint_position.tolist(),
        "gripper_position": gripper_position.tolist(),
        "ctrl": data.ctrl.astype(float).tolist() if model.nu else [],
    }


def save_snapshot(model, data, mujoco, args: argparse.Namespace) -> bool:
    if args.no_snapshot:
        return False
    pixels = render_image(model, data, mujoco, args.camera, max(args.image_size, 512))
    snapshot = args.snapshot.expanduser().resolve()
    snapshot.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pixels).save(snapshot)
    return True


def write_summary(path: Path, summary: dict[str, Any]) -> None:
    output = path.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2), encoding="utf-8")


def main() -> int:
    args = parse_args()
    model_path = args.model.expanduser().resolve()
    if not model_path.exists():
        print(f"Model file not found: {model_path}", file=sys.stderr)
        return 1

    mujoco = load_mujoco()
    install_mujoco_unraisable_filter()
    model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)
    set_initial_pose(model, data, mujoco, args.initial_pose)
    block_pos_overridden = set_freejoint_position(model, data, mujoco, "pi05_green_block_freejoint", args.block_pos)

    obs, state_source = make_droid_observation(model, data, mujoco, args)
    observation_images = save_policy_observation_images(obs, args.save_observation_prefix)
    schema_summary: dict[str, Any] | None = None
    if args.dry_run_schema:
        schema_summary = validate_openpi_schema(obs, args)

    checkpoint_summary: dict[str, Any] | None = None
    if args.checkpoint is not None and not args.mock_policy:
        checkpoint_summary = checkpoint_diagnostics(args.checkpoint)
        if args.check_checkpoint:
            summary = {
                "model": str(model_path),
                "nq": int(model.nq),
                "nv": int(model.nv),
                "nu": int(model.nu),
                "state_source": state_source,
                "adapter": model_adapter(model, mujoco),
                "checkpoint": checkpoint_summary,
                "schema": schema_summary,
                "observation_images": observation_images,
                "initial_state": current_droid_state_summary(model, data, mujoco),
                "block_pos_overridden": block_pos_overridden,
                "status": "checkpoint_ok" if checkpoint_summary["likely_complete"] else "checkpoint_not_ready",
            }
            write_summary(args.output_summary, summary)
            print(json.dumps(summary, indent=2))
            return 0 if checkpoint_summary["likely_complete"] else 2
        try:
            raise_for_bad_checkpoint(args.checkpoint)
        except CheckpointLoadError as exc:
            summary = {
                "model": str(model_path),
                "state_source": state_source,
                "adapter": model_adapter(model, mujoco),
                "checkpoint": checkpoint_summary,
                "schema": schema_summary,
                "observation_images": observation_images,
                "initial_state": current_droid_state_summary(model, data, mujoco),
                "block_pos_overridden": block_pos_overridden,
                "status": "checkpoint_not_ready",
                "error": str(exc),
            }
            write_summary(args.output_summary, summary)
            print(str(exc), file=sys.stderr)
            print(json.dumps(summary, indent=2))
            return 2

    if args.dry_run_schema:
        summary = {
            "model": str(model_path),
            "nq": int(model.nq),
            "nv": int(model.nv),
            "nu": int(model.nu),
            "state_source": state_source,
            "adapter": model_adapter(model, mujoco),
            "checkpoint": checkpoint_summary,
            "schema": schema_summary,
            "observation_images": observation_images,
            "initial_state": current_droid_state_summary(model, data, mujoco),
            "block_pos_overridden": block_pos_overridden,
            "status": "schema_ok",
        }
        write_summary(args.output_summary, summary)
        print(json.dumps(summary, indent=2))
        return 0

    try:
        policy, policy_source = create_policy(args)
    except CheckpointLoadError as exc:
        summary = {
            "model": str(model_path),
            "state_source": state_source,
            "adapter": model_adapter(model, mujoco),
            "checkpoint": checkpoint_summary,
            "schema": schema_summary,
            "observation_images": observation_images,
            "initial_state": current_droid_state_summary(model, data, mujoco),
            "block_pos_overridden": block_pos_overridden,
            "status": "policy_load_failed",
            "error": str(exc),
        }
        write_summary(args.output_summary, summary)
        print(str(exc), file=sys.stderr)
        print(json.dumps(summary, indent=2))
        return 2

    adapter = model_adapter(model, mujoco)
    selected_chunks: list[np.ndarray] = []
    chunk_summaries: list[dict[str, Any]] = []
    applied_actions = 0
    total_policy_reported_ms = 0.0
    total_wall_ms = 0.0
    frames: list[np.ndarray] = []
    success = make_success_summary(model, data, mujoco, args)
    if args.rollout_gif is not None:
        frames.append(render_image(model, data, mujoco, args.camera, max(args.image_size, 512)))

    for chunk_index in range(max(args.num_policy_chunks, 1)):
        obs, state_source = make_droid_observation(model, data, mujoco, args)
        start = time.monotonic()
        result = policy.infer(obs)
        wall_ms = (time.monotonic() - start) * 1000.0
        actions = np.asarray(result["actions"], dtype=np.float32)
        if actions.ndim != 2 or actions.shape[1] != 8:
            print(f"Expected pi05_droid actions with shape [T, 8], got {actions.shape}", file=sys.stderr)
            return 1

        execute_count = actions.shape[0] if args.open_loop_actions <= 0 else min(args.open_loop_actions, actions.shape[0])
        selected = actions[:execute_count]
        selected_chunks.append(selected)
        total_policy_reported_ms += float(result.get("policy_timing", {}).get("infer_ms", 0.0))
        total_wall_ms += wall_ms

        chunk_applied = 0
        if not args.output_only and adapter in {"franka_panda_droid", "six_dof_arm"}:
            for action in selected:
                chunk_applied += apply_droid_actions_to_model(model, data, mujoco, action[None, :], args)
                applied_actions += 1
                if args.rollout_gif is not None and applied_actions % max(args.gif_frame_stride, 1) == 0:
                    frames.append(render_image(model, data, mujoco, args.camera, max(args.image_size, 512)))
                success = make_success_summary(model, data, mujoco, args)
                if success["success"] and not args.no_stop_on_success:
                    break
        elif not args.output_only:
            print(
                f"Policy output was not applied: this model has nu={model.nu}, while pi05_droid returns 8-D DROID actions.",
                file=sys.stderr,
            )

        chunk_summaries.append(
            {
                "chunk_index": chunk_index,
                "returned_actions": int(actions.shape[0]),
                "selected_actions": int(selected.shape[0]),
                "applied_actions": int(chunk_applied),
                "policy_reported_ms": float(result.get("policy_timing", {}).get("infer_ms", 0.0)),
                "wall_ms": wall_ms,
                "success": success,
            }
        )
        if success["success"] and not args.no_stop_on_success:
            break

    actions = np.concatenate(selected_chunks, axis=0) if selected_chunks else np.zeros((0, 8), dtype=np.float32)

    snapshot_saved = save_snapshot(model, data, mujoco, args)
    gif_output = save_rollout_gif(frames, args.rollout_gif, args.gif_fps) if args.rollout_gif is not None else None

    action_output = args.output_actions.expanduser().resolve()
    action_output.parent.mkdir(parents=True, exist_ok=True)
    np.save(action_output, actions)

    summary = {
        "model": str(model_path),
        "nq": int(model.nq),
        "nv": int(model.nv),
        "nu": int(model.nu),
        "policy_source": policy_source,
        "config": args.config,
        "prompt": args.prompt,
        "state_source": state_source,
        "adapter": adapter,
        "schema": schema_summary,
        "observation_images": observation_images,
        "checkpoint": checkpoint_summary,
        "block_pos_overridden": block_pos_overridden,
        "block_pos": args.block_pos,
        "action_semantics": "DROID joint_velocity[7] + gripper_position[1]",
        "num_policy_chunks_requested": int(args.num_policy_chunks),
        "num_policy_chunks_executed": len(chunk_summaries),
        "open_loop_actions": int(args.open_loop_actions),
        "control_hz": float(args.control_hz),
        "joint_velocity_scale": float(args.joint_velocity_scale),
        "gripper_action_mode": args.gripper_action_mode,
        "steps_per_action": int(args.steps_per_action),
        "action_shape": list(actions.shape),
        "action_min": float(actions.min()) if actions.size else 0.0,
        "action_max": float(actions.max()) if actions.size else 0.0,
        "action_mean": float(actions.mean()) if actions.size else 0.0,
        "policy_reported_ms": total_policy_reported_ms,
        "wall_ms": total_wall_ms,
        "applied_actions": applied_actions,
        "chunks": chunk_summaries,
        "success": success,
        "final_state": current_droid_state_summary(model, data, mujoco),
        "action_output": str(action_output),
        "snapshot_output": str(args.snapshot.expanduser().resolve()) if snapshot_saved else None,
        "rollout_gif": gif_output,
        "status": "ok",
    }
    write_summary(args.output_summary, summary)

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
