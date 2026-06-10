# Humaniod Robot pi0.5 Franka Demo

This repo contains MuJoCo demos for robot arms and humanoid models, with the
main current workflow focused on running OpenPI pi0.5-DROID on a Franka Panda
scene.

## Main Files

- `scripts/pi05_mujoco_bridge_demo.py`: build observations, run pi0.5, apply
  actions to Franka, and save rollout outputs.
- `scripts/render_pi05_rollout.py`: render saved action chunks as GIFs.
- `third_party/mujoco_menagerie/franka_emika_panda/pi05_scene.xml`: Franka
  Panda scene used for pi0.5 reproduction.
- `checkpoints/pi05_droid`: local pi0.5-DROID checkpoint link.

## Setup

Install basic MuJoCo dependencies:

```bash
python -m pip install -r requirements.txt
```

For OpenPI inference, use the existing OpenPI environment:

```bash
conda activate openpi
```

On headless machines, render with EGL:

```bash
export MUJOCO_GL=egl
```

## Franka pi0.5

Validate the observation schema without loading weights:

```bash
conda run -n openpi python scripts/pi05_mujoco_bridge_demo.py \
  --mock-policy \
  --dry-run-schema \
  --no-snapshot \
  --output-summary franka_pi05_schema_summary.json
```

Run one real pi0.5 inference:

```bash
conda run -n openpi env MUJOCO_GL=egl XLA_FLAGS=--xla_gpu_autotune_level=0 \
  python scripts/pi05_mujoco_bridge_demo.py \
  --checkpoint checkpoints/pi05_droid \
  --prompt "pick up the green block" \
  --output-actions franka_pi05_real_action_chunk.npy \
  --output-summary franka_pi05_real_bridge_summary.json \
  --snapshot franka_pi05_real_snapshot.png
```

Run the current observation-adapted closed-loop rollout:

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

Render a saved action chunk:

```bash
conda run -n openpi env MUJOCO_GL=egl python scripts/render_pi05_rollout.py \
  --actions franka_pi05_real_action_chunk.npy \
  --output franka_pi05_real_rollout.gif
```

## Outputs

- `*_actions.npy`: returned pi0.5 action chunks.
- `*_summary.json`: rollout and adapter metadata.
- `*_snapshot.png`: final rendered frame.
- `*_rollout.gif`: rollout visualization.

## Extra Models

Check or view the simple arm, AgiBot G2, and Unitree G1 models:

```bash
python scripts/check_model.py
python scripts/visualize_arm.py
python scripts/visualize_agibot_g2.py
python scripts/visualize_unitree_g1.py
```

## Notes

The usable local checkpoint is
`/home/suncc/.cache/openpi/openpi-assets/checkpoints/pi05_droid`, linked here as
`checkpoints/pi05_droid`. Do not commit generated rollouts, images, NumPy
arrays, or model weights.
