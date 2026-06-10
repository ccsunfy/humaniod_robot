# Humaniod Robot MuJoCo Arm Demo

This directory contains a standalone MuJoCo example for building and visualizing
a fixed-base 6-DoF robot arm with a simple parallel gripper.

The directory name follows the requested spelling: `humaniod_robot`.

## Files

- `models/robot_arm.xml`: MJCF model for the robot arm, gripper, actuators,
  camera, lights, and scene objects.
- `models/agibot_g2_collision.xml`: MuJoCo-compatible AgiBot Genie G2 model
  generated from the official URDF. This version uses primitive collision
  geometry and proxy capsules, so it does not depend on FBX/STL mesh downloads.
- `scripts/visualize_arm.py`: Interactive MuJoCo viewer with a small demo
  motion.
- `scripts/convert_agibot_g2_urdf_to_mjcf.py`: Converts the downloaded official
  AgiBot G2 URDF into mesh-free MJCF.
- `scripts/visualize_agibot_g2.py`: Interactive viewer for the AgiBot G2 model.
- `scripts/visualize_unitree_g1.py`: Interactive viewer for the official
  Unitree G1 29-DoF humanoid model.
- `scripts/pi05_mujoco_bridge_demo.py`: Builds a DROID-style observation from a
  MuJoCo model, runs or mocks a pi0.5-DROID policy, saves the returned action
  chunk, and optionally applies it to the 6-DoF arm through a conservative
  adapter.
- `scripts/render_snapshot.py`: Offscreen renderer that saves a PNG image.
- `scripts/check_model.py`: XML and optional MuJoCo compile check.
- `third_party/agibot_g2/urdf/G2.urdf`: Official AgiBot Genie G2 URDF downloaded
  from `AgibotTech/genie_sim`.
- `third_party/unitree_mujoco/g1`: Official Unitree G1 MJCF and STL mesh assets
  extracted from `unitreerobotics/unitree_mujoco`.
- `requirements.txt`: Python dependencies.

## Install

From this directory:

```bash
python -m pip install -r requirements.txt
```

If you run on a headless machine, set a MuJoCo OpenGL backend before rendering:

```bash
export MUJOCO_GL=egl
```

If EGL is unavailable, try:

```bash
export MUJOCO_GL=osmesa
```

## Run

Check the model:

```bash
python scripts/check_model.py
```

Open the interactive viewer:

```bash
python scripts/visualize_arm.py
```

Render a snapshot:

```bash
python scripts/render_snapshot.py --output arm_snapshot.png
```

## AgiBot Genie G2

The official URDF was downloaded from:

```text
https://github.com/AgibotTech/genie_sim
```

Generate the MuJoCo-compatible model:

```bash
python scripts/convert_agibot_g2_urdf_to_mjcf.py
```

Check it:

```bash
python scripts/check_model.py --model models/agibot_g2_collision.xml
```

Render a G2 snapshot:

```bash
python scripts/render_snapshot.py \
  --model models/agibot_g2_collision.xml \
  --output agibot_g2_snapshot.png
```

Open the interactive G2 viewer:

```bash
python scripts/visualize_agibot_g2.py
```

In this environment, the generated G2 MJCF compiles successfully. The
interactive viewer may depend on the local X11/OpenGL driver stack.

## Unitree G1 Humanoid

The official Unitree G1 model was downloaded from:

```text
https://github.com/unitreerobotics/unitree_mujoco
```

Check the 29-DoF G1 model:

```bash
python scripts/check_model.py --model third_party/unitree_mujoco/g1/scene_29dof.xml
```

Render a G1 snapshot:

```bash
python scripts/render_snapshot.py \
  --model third_party/unitree_mujoco/g1/scene_29dof.xml \
  --output unitree_g1_snapshot.png \
  --camera auto \
  --steps 0
```

Open the interactive G1 viewer:

```bash
python scripts/visualize_unitree_g1.py
```

The viewer holds the initial standing pose by default. Use `--simulate` only if
you want physics stepping; without a balance controller, a floating-base
humanoid can fall.

## Controls

The demo uses position actuators for:

1. Base yaw
2. Shoulder pitch
3. Elbow pitch
4. Wrist roll
5. Wrist pitch
6. Wrist yaw
7. Left gripper finger
8. Right gripper finger

Edit the target array in `scripts/visualize_arm.py` if you want a fixed pose or
custom motion.

## pi0.5 on Franka Panda

The local OpenPI repo is expected at:

```text
/home/suncc/suncc/openpi
```

`pi05_droid` returns a DROID/Franka-style action chunk with shape `[T, 8]`.
For the pretrained DROID runtime, the first 7 dimensions are joint-velocity
actions and the 8th dimension is gripper position. The default model is now the
Franka Panda scene from MuJoCo Menagerie:

```text
third_party/mujoco_menagerie/franka_emika_panda/pi05_scene.xml
```

The script builds a DROID-style observation from MuJoCo, validates it against the
OpenPI `pi05_droid` input transform, and adapts the returned DROID action chunk
to the Panda position actuators by conservatively integrating joint velocities.
This DROID action space is not the same as Unitree G1's 29 actuators, so Unitree
is treated as state-only/output-only unless a separate humanoid action adapter is
added.

Validate the Franka observation schema without loading policy weights:

```bash
conda run -n openpi python scripts/pi05_mujoco_bridge_demo.py \
  --mock-policy \
  --dry-run-schema \
  --no-snapshot \
  --output-summary franka_pi05_schema_summary.json
```

Check the MuJoCo-to-action-to-control path without a real checkpoint:

```bash
conda run -n openpi python scripts/pi05_mujoco_bridge_demo.py \
  --mock-policy \
  --no-snapshot \
  --output-actions franka_pi05_action_chunk.npy \
  --output-summary franka_pi05_bridge_summary.json
```

Check whether the local pi0.5-DROID checkpoint is complete before trying to load
Orbax weights:

```bash
conda run -n openpi python scripts/pi05_mujoco_bridge_demo.py \
  --checkpoint checkpoints/pi05_droid \
  --check-checkpoint \
  --dry-run-schema \
  --no-snapshot \
  --output-summary franka_pi05_checkpoint_summary.json
```

Run real pi0.5-DROID inference after the checkpoint is fully downloaded:

```bash
conda run -n openpi env MUJOCO_GL=egl XLA_FLAGS=--xla_gpu_autotune_level=0 \
  python scripts/pi05_mujoco_bridge_demo.py \
  --checkpoint checkpoints/pi05_droid \
  --output-actions franka_pi05_real_action_chunk.npy \
  --output-summary franka_pi05_real_bridge_summary.json \
  --snapshot franka_pi05_real_snapshot.png \
  --prompt "pick up the green block"
```

Run a longer closed-loop rollout. This repeatedly queries pi0.5, executes only
the first 8 actions from each returned chunk, and stops early if the green block
is lifted above the configured height:

```bash
conda run -n openpi env MUJOCO_GL=egl XLA_FLAGS=--xla_gpu_autotune_level=0 \
  python scripts/pi05_mujoco_bridge_demo.py \
  --checkpoint checkpoints/pi05_droid \
  --prompt "pick up the green block" \
  --num-policy-chunks 10 \
  --open-loop-actions 8 \
  --success-height 0.16 \
  --rollout-gif franka_pi05_closed_loop_rollout.gif \
  --output-actions franka_pi05_closed_loop_actions.npy \
  --output-summary franka_pi05_closed_loop_summary.json \
  --snapshot franka_pi05_closed_loop_snapshot.png
```

The currently successful observation-adapted setup uses separate base/wrist
policy cameras, initializes the Franka near a pre-grasp state, places the block
under the gripper, and uses the inverted local gripper mapping needed by this
MuJoCo actuator:

```bash
conda run -n openpi env MUJOCO_GL=egl XLA_FLAGS=--xla_gpu_autotune_level=0 \
  python scripts/pi05_mujoco_bridge_demo.py \
  --checkpoint checkpoints/pi05_droid \
  --prompt "lift the green block" \
  --initial-pose block_pregrasp \
  --block-pos 0.60 0.00 0.11 \
  --gripper-action-mode inverted \
  --num-policy-chunks 15 \
  --open-loop-actions 8 \
  --success-height 0.16 \
  --rollout-gif franka_pi05_observation_pregrasp_inverted_rollout.gif \
  --save-observation-prefix franka_pi05_observation_pregrasp_inverted_obs \
  --output-actions franka_pi05_observation_pregrasp_inverted_actions.npy \
  --output-summary franka_pi05_observation_pregrasp_inverted_summary.json \
  --snapshot franka_pi05_observation_pregrasp_inverted_snapshot.png
```

Render the saved action chunk as a GIF rollout:

```bash
conda run -n openpi env MUJOCO_GL=egl python scripts/render_pi05_rollout.py \
  --actions franka_pi05_real_action_chunk.npy \
  --output franka_pi05_real_rollout.gif
```

Resume the Hugging Face checkpoint download if the local directory contains
`.incomplete` files or the script reports that `params` is suspiciously small:

```bash
HF_HUB_ENABLE_HF_TRANSFER=1 \
conda run -n openpi huggingface-cli download ankile/openpi-pi05-droid-pretrained \
  --local-dir /home/suncc/suncc/openpi/checkpoints/pi05_droid_hf \
  --local-dir-use-symlinks False
```

Current local status on 2026-06-09: the Franka schema and mock rollout pass. A
complete official OpenPI cache was found at
`/home/suncc/.cache/openpi/openpi-assets/checkpoints/pi05_droid` and linked into
this project as `checkpoints/pi05_droid`. The incomplete Hugging Face mirror at
`/home/suncc/suncc/openpi/checkpoints/pi05_droid_hf` should not be used unless
it is redownloaded; it contains a partial OCDBT shard and caused Orbax to fail
with a truncated zstd stream.

Inspect pi0.5 output on Unitree G1 without applying it to the humanoid:

```bash
conda run -n openpi python scripts/pi05_mujoco_bridge_demo.py \
  --model third_party/unitree_mujoco/g1/scene_29dof.xml \
  --camera auto \
  --mock-policy \
  --output-only
```

The script saves:

- `franka_pi05_action_chunk.npy`: returned `[T, 8]` action chunk.
- `franka_pi05_bridge_summary.json`: model, action-shape, timing, and adapter
  metadata.
- `franka_pi05_snapshot.png`: final MuJoCo snapshot when rendering works.
