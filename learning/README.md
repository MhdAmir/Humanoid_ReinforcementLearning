# Learning RL Agents

Train EROS policies with [Brax](https://github.com/google/brax) PPO or
[RSL-RL](https://github.com/leggedrobotics/rsl_rl).

## Brax PPO

```bash
python learning/train_jax_ppo.py --env_name=ErosJoystickFlatTerrain
```

Add `--impl warp` to use the MuJoCo Warp backend. Use `--help` to see all
options. Logs and checkpoints are saved in the `logs` directory.

## RSL-RL

Requires `uv sync --extra learning`.

```bash
python learning/train_rsl_rl.py --env_name=ErosJoystickFlatTerrain
```

## Striker pipeline (DAgger)

`train_dagger.py` distils a striker teacher into a student (stage 3); see the
main README for all 4 stages, or run `notebooks/kaggle_train_eros.ipynb`.

## ONNX export

`export_onnx.py --checkpoint_path <run>/checkpoints --output policy.onnx`
exports any PPO or DAgger checkpoint.
