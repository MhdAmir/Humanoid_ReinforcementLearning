# Copyright 2025 DeepMind Technologies Limited
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Stage 3 of the EROS striker pipeline: distil teacher -> student (DAgger).

The teacher is a Brax PPO checkpoint trained on obs["state"] (true ball/goal).
The student is a Brax PPO policy network of the same shape that reads
obs["student_state"] (history of noisy, delayed, FOV-masked ball/goal).

Each iteration rolls out the vectorised, domain-randomised env. Every env
follows the teacher with probability beta (decayed to 0) and the student
otherwise; every visited state is labelled with the teacher's deterministic
action. The student's deterministic action (tanh of the mean) is regressed
onto the labels over a buffer of the most recent iterations (DAgger, Ross et
al. 2011).

The output is a Brax PPO checkpoint (teacher normaliser, student policy,
teacher value function) that train_jax_ppo.py can resume from with
--policy_obs_key=student_state for stage 4, and that export_onnx.py exports.

Usage:
  python learning/train_dagger.py --env_name=ErosStrikerKick \
      --teacher_checkpoint=logs/ErosStrikerKick-.../checkpoints
"""

import functools
import json
import time

from absl import app
from absl import flags
from brax.training.acme import running_statistics
from brax.training.agents.ppo import checkpoint as ppo_checkpoint
from brax.training.agents.ppo import networks as ppo_networks
from etils import epath
import jax
import jax.numpy as jp
import optax

from mujoco_playground import registry
from mujoco_playground import wrapper

_ENV_NAME = flags.DEFINE_string("env_name", "ErosStrikerKick", "Environment.")
_TEACHER = flags.DEFINE_string(
    "teacher_checkpoint",
    None,
    "Teacher checkpoint: a step dir or a run's `checkpoints` dir (latest).",
    required=True,
)
_IMPL = flags.DEFINE_enum("impl", "jax", ["jax", "warp"], "MJX backend.")
_LOGDIR = flags.DEFINE_string("logdir", "logs", "Parent dir for the run.")
_SEED = flags.DEFINE_integer("seed", 0, "Random seed.")
_NUM_ENVS = flags.DEFINE_integer("num_envs", 1024, "Parallel envs.")
_UNROLL = flags.DEFINE_integer("unroll_length", 25, "Env steps per iteration.")
_ITERS = flags.DEFINE_integer("num_iterations", 400, "DAgger iterations.")
_BUFFER_ITERS = flags.DEFINE_integer(
    "buffer_iterations", 4, "How many recent iterations the buffer keeps."
)
_BETA_ITERS = flags.DEFINE_integer(
    "beta_decay_iterations", 100, "Iterations over which beta goes 1 -> 0."
)
_EPOCHS = flags.DEFINE_integer("epochs", 2, "Passes over the buffer per iter.")
_MINIBATCH = flags.DEFINE_integer("minibatch_size", 4096, "Minibatch size.")
_LR = flags.DEFINE_float("learning_rate", 3e-4, "Adam learning rate.")
_SAVE_EVERY = flags.DEFINE_integer("save_every", 50, "Checkpoint interval.")
_STUDENT_KEY = "student_state"


def _resolve_step_dir(path: epath.Path) -> epath.Path:
  if (path / "ppo_network_config.json").exists():
    return path
  steps = sorted(
      (p for p in path.iterdir() if p.is_dir() and p.name.isdigit()),
      key=lambda p: int(p.name),
  )
  if not steps:
    raise ValueError(f"No checkpoint step directories in {path}")
  return steps[-1]


def _network_factory(net_cfg: dict, policy_obs_key: str):
  return functools.partial(
      ppo_networks.make_ppo_networks,
      policy_hidden_layer_sizes=tuple(net_cfg["policy_hidden_layer_sizes"]),
      value_hidden_layer_sizes=tuple(net_cfg["value_hidden_layer_sizes"]),
      policy_obs_key=policy_obs_key,
      value_obs_key=net_cfg.get("value_obs_key", "privileged_state"),
  )


def main(argv):
  del argv
  env_name = _ENV_NAME.value
  num_envs = _NUM_ENVS.value
  teacher_dir = _resolve_step_dir(epath.Path(_TEACHER.value))
  print(f"Teacher: {teacher_dir}")
  teacher_cfg = json.loads(
      (teacher_dir / "ppo_network_config.json").read_text()
  )
  net_cfg = teacher_cfg["network_factory_kwargs"]
  teacher_params = ppo_checkpoint.load(teacher_dir)
  normalizer_params, teacher_policy, teacher_value = teacher_params

  # Env (vectorised, domain-randomised, auto-reset) like Brax PPO does.
  env_cfg = registry.get_default_config(env_name)
  env = registry.load(env_name, config_overrides={"impl": _IMPL.value})
  key = jax.random.PRNGKey(_SEED.value)
  key, k_rand, k_reset, k_init = jax.random.split(key, 4)
  randomizer = registry.get_domain_randomizer(env_name)
  v_rand = (
      functools.partial(randomizer, rng=jax.random.split(k_rand, num_envs))
      if randomizer
      else None
  )
  venv = wrapper.wrap_for_brax_training(
      env,
      episode_length=env_cfg.episode_length,
      action_repeat=1,
      randomization_fn=v_rand,
  )

  obs_size = {k: v for k, v in env.observation_size.items()}
  action_size = env.action_size
  normalize = running_statistics.normalize

  teacher_net = _network_factory(net_cfg, net_cfg.get("policy_obs_key", "state"))(
      obs_size, action_size, preprocess_observations_fn=normalize
  )
  student_factory = _network_factory(net_cfg, _STUDENT_KEY)
  student_net = student_factory(
      obs_size, action_size, preprocess_observations_fn=normalize
  )
  student_policy = student_net.policy_network.init(k_init)

  def det_action(net, policy_params, obs):
    logits = net.policy_network.apply(normalizer_params, policy_params, obs)
    return jp.tanh(logits[..., :action_size])

  teacher_act = functools.partial(det_action, teacher_net, teacher_policy)

  optimizer = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(_LR.value))
  opt_state = optimizer.init(student_policy)

  @jax.jit
  def rollout(env_state, student_params, beta, key):
    def body(carry, _):
      env_state, key = carry
      key, k_mix = jax.random.split(key)
      obs = env_state.obs
      a_teacher = teacher_act(obs)
      a_student = det_action(student_net, student_params, obs)
      use_teacher = jax.random.bernoulli(k_mix, beta, (num_envs, 1))
      action = jp.where(use_teacher, a_teacher, a_student)
      next_state = venv.step(env_state, action)
      out = (
          obs[_STUDENT_KEY],
          a_teacher,
          next_state.reward,
          next_state.done,
          jp.mean(jp.square(a_student - a_teacher)),
      )
      return (next_state, key), out

    (env_state, _), (obs, labels, rew, done, mse) = jax.lax.scan(
        body, (env_state, key), None, length=_UNROLL.value
    )
    return env_state, obs.reshape(-1, obs.shape[-1]), labels.reshape(
        -1, action_size
    ), jp.mean(rew), jp.mean(done), jp.mean(mse)

  def loss_fn(params, obs, labels):
    pred = det_action(student_net, params, {_STUDENT_KEY: obs})
    return jp.mean(jp.square(pred - labels))

  @jax.jit
  def train_epoch(params, opt_state, buf_obs, buf_labels, key):
    n = buf_obs.shape[0]
    mb = min(_MINIBATCH.value, n)
    num_mb = n // mb
    perm = jax.random.permutation(key, n)[: num_mb * mb].reshape(num_mb, mb)

    def step(carry, idx):
      params, opt_state = carry
      loss, grads = jax.value_and_grad(loss_fn)(
          params, buf_obs[idx], buf_labels[idx]
      )
      updates, opt_state = optimizer.update(grads, opt_state, params)
      return (optax.apply_updates(params, updates), opt_state), loss

    (params, opt_state), losses = jax.lax.scan(step, (params, opt_state), perm)
    return params, opt_state, jp.mean(losses)

  # Run dir + checkpoint config (network = student policy, teacher value).
  run_dir = (
      epath.Path(_LOGDIR.value).resolve()
      / f"{env_name}-dagger-{time.strftime('%Y%m%d-%H%M%S')}"
  )
  ckpt_dir = run_dir / "checkpoints"
  ckpt_dir.mkdir(parents=True, exist_ok=True)
  ckpt_config = ppo_checkpoint.network_config(
      observation_size=obs_size,
      action_size=action_size,
      normalize_observations=True,
      network_factory=student_factory,
  )
  (run_dir / "dagger_flags.json").write_text(
      json.dumps(
          {k: v.value for k, v in flags.FLAGS.__flags.items() if k in {
              "env_name", "teacher_checkpoint", "impl", "seed", "num_envs",
              "unroll_length", "num_iterations", "buffer_iterations",
              "beta_decay_iterations", "epochs", "minibatch_size",
              "learning_rate"}},
          indent=1,
      )
  )
  print(f"Logs: {run_dir}")

  def save(it):
    ppo_checkpoint.save(
        ckpt_dir,
        it,
        (normalizer_params, student_policy, teacher_value),
        ckpt_config,
    )

  env_state = jax.jit(venv.reset)(jax.random.split(k_reset, num_envs))
  buf_obs, buf_labels = [], []
  t0 = time.time()
  for it in range(1, _ITERS.value + 1):
    beta = max(0.0, 1.0 - (it - 1) / max(1, _BETA_ITERS.value))
    key, k_roll = jax.random.split(key)
    env_state, obs, labels, rew, done, mse = rollout(
        env_state, student_policy, beta, k_roll
    )
    buf_obs.append(obs)
    buf_labels.append(labels)
    buf_obs, buf_labels = (
        buf_obs[-_BUFFER_ITERS.value :],
        buf_labels[-_BUFFER_ITERS.value :],
    )
    all_obs = jp.concatenate(buf_obs)
    all_labels = jp.concatenate(buf_labels)
    for _ in range(_EPOCHS.value):
      key, k_ep = jax.random.split(key)
      student_policy, opt_state, loss = train_epoch(
          student_policy, opt_state, all_obs, all_labels, k_ep
      )
    if it % 10 == 0 or it == 1:
      print(
          f"iter {it:4d}  beta={beta:.2f}  loss={float(loss):.4f}  "
          f"rollout_mse={float(mse):.4f}  reward/step={float(rew):.4f}  "
          f"done_rate={float(done):.4f}  ({time.time() - t0:.0f}s)",
          flush=True,
      )
    if it % _SAVE_EVERY.value == 0 or it == _ITERS.value:
      save(it)
  print(f"Done. Student checkpoint: {ckpt_dir}")
  print(
      "Stage 4: python learning/train_jax_ppo.py --env_name="
      f"{env_name} --policy_obs_key={_STUDENT_KEY} "
      f"--load_checkpoint_path={ckpt_dir}"
  )


def run():
  app.run(main)


if __name__ == "__main__":
  run()
