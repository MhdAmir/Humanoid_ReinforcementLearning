# EROS locomotion (MuJoCo Playground)

GPU-accelerated joystick locomotion training for the **EROS** humanoid, built on
[MuJoCo Playground](https://github.com/google-deepmind/mujoco_playground) and
[MuJoCo MJX](https://github.com/google-deepmind/mujoco/tree/main/mjx).

This repository is trimmed down to the EROS robot only. It tracks the last
JAX-based Playground code (`playground` 0.2.x, upstream commit `838cf06`) on
**MuJoCo / MJX 4.0.1**. Playground 1.x is a separate PyTorch + MuJoCo Warp
rewrite that has no locomotion environments, so it is not used here.

Environments:

| Name | Scene |
|------|-------|
| `ErosJoystickFlatTerrain` | `mujoco_playground/_src/locomotion/eros/xmls/scene_mjx_feetonly_flat_terrain.xml` |
| `ErosJoystickRoughTerrain` | `mujoco_playground/_src/locomotion/eros/xmls/scene_mjx_feetonly_rough_terrain.xml` |
| `ErosStrikerChase` | `mujoco_playground/_src/locomotion/eros/xmls/scene_mjx_feetonly_striker.xml` |
| `ErosStrikerKick` | same scene |

### Striker (ball kicking)

`eros/striker.py` adapts *Learning Agile Striker Skills for Humanoid Soccer
Robots from Noisy Sensory Input* (Xu et al., arXiv:2512.06571) to EROS on a
RoboCup KidSize field (9 m x 6 m, opponent goal at +x). The policy controls the
12 leg joints plus neck (pan) and head (tilt).

| Stage | Command | Policy input |
|---|---|---|
| 1. Chase | `train_jax_ppo.py --env_name=ErosStrikerChase` | `state`: true ball/goal (teacher) |
| 2. Kick | `train_jax_ppo.py --env_name=ErosStrikerKick --load_checkpoint_path=<stage 1>` | `state` |
| 3. DAgger | `train_dagger.py --teacher_checkpoint=<stage 2>` | `student_state` |
| 4. Fine-tune | `train_jax_ppo.py --env_name=ErosStrikerKick --policy_obs_key=student_state --load_checkpoint_path=<stage 3>` | `student_state` |

`student_state` is a 50-frame history (1 s) of proprioception plus the
perceived ball and goal. Ball detections arrive at 10 Hz with up to 60 ms
delay and velocity-dependent noise, and are zeros when the ball is outside the
head camera's field of view. Ball and goal positions are relative to the torso
in the robot's yaw-only heading frame (x forward, y left), in metres. On the
real robot they come from a ball detector plus head kinematics, and from
localisation/odometry for the goal.

Differences from the paper: stage 4 uses plain PPO instead of constrained RL
(N-P3O), and the student is an MLP over the flattened history instead of a 1D
CNN encoder, so it exports to ONNX with the same tool.

Guessed values to replace with your robot's: camera pose and field of view
(`camera` site in `eros_mjx_feetonly.xml`, `camera_config`), neck/head ranges
(`head_config`), and ball radius/mass (striker scene XML).

## Installation

> [!IMPORTANT]
> Requires Python 3.12 or 3.13 (TensorFlow, used for ONNX export, has no 3.14 wheels).

1. [Install uv](https://docs.astral.sh/uv/getting-started/installation/)
2. `uv sync --python 3.12 --extra cuda --extra notebooks --extra test`
   (add `--extra tf-export` for the TensorFlow ONNX cells in `locomotion.ipynb`)
3. Activate: `source .venv/bin/activate`
4. Check the GPU backend: `python -c "import jax; print(jax.default_backend())"` should print `gpu`.

## Training

```bash
python learning/train_jax_ppo.py --env_name ErosJoystickFlatTerrain
```

To use the MuJoCo Warp backend instead of the JAX backend (NVIDIA GPU only):

```bash
python learning/train_jax_ppo.py --env_name ErosJoystickFlatTerrain --impl warp
```

Logs and checkpoints are written to `logs/`. See `python learning/train_jax_ppo.py --help`
for all options. The notebook `learning/notebooks/locomotion.ipynb` trains EROS
and exports the policy to ONNX.

### Training on Kaggle

Open `learning/notebooks/kaggle_train_eros.ipynb` on Kaggle with *GPU T4 x2*
and *Internet* on, check the settings cell, then *Save Version → Save & Run All*.
The notebook installs from `uv.lock` and runs the 4 striker stages. It exports
`eros_striker_teacher.onnx` and `eros_striker_student.onnx` and zips everything
into `/kaggle/working`. Finished stages can be skipped by pointing at their
checkpoints, so a run can continue across 12 h sessions.

### Export to ONNX

```bash
python learning/export_onnx.py --checkpoint_path logs/<run>/checkpoints --output eros_policy.onnx
```

This needs no TensorFlow, and it checks the exported model against Brax's own
inference.

## Tools

- `view_eros.py` — open the EROS model in the MuJoCo viewer (IMU and foot sites highlighted).
- `run_onnx.py [policy.onnx] [env_name]` — run an exported joystick ONNX policy in the viewer with a command GUI (native MuJoCo, real time). `--headless N` simulates N seconds without a GUI.
- `run_striker_onnx.py policy.onnx` — run an exported striker policy (teacher or student, detected from the input size) with the same perception model as in training. `--headless N` works here too.
- `rollout_render.py` — render a rollout to video.

## GPU precision

On Ampere and newer NVIDIA GPUs (RTX 30/40 series), JAX uses TF32 for matmuls by
default, which can hurt RL stability. Run
`export JAX_DEFAULT_MATMUL_PRECISION=highest` before training.

## License

Based on MuJoCo Playground by Google DeepMind, licensed under the Apache License,
Version 2.0 (see [LICENSE](LICENSE)). The rough-terrain texture is from
[Polyhaven](https://polyhaven.com/a/rock_face) (CC0).
