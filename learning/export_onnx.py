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
"""Export a Brax PPO checkpoint (from train_jax_ppo.py) to ONNX.

The graph is built directly with `onnx.helper`, so TensorFlow is not needed.
It contains observation normalization, the policy MLP and the deterministic
tanh squashing, i.e. it matches `make_inference_fn(params, deterministic=True)`.

Input  "obs"                : float32 [1, obs_size]   (the policy_obs_key obs)
Output "continuous_actions" : float32 [1, action_size]

Usage:
  python learning/export_onnx.py \
      --checkpoint_path logs/ErosStrikerKick-...-student/checkpoints \
      --output eros_striker_student.onnx
"""

from absl import app
from absl import flags
import json

from brax.training.acme import running_statistics
from brax.training.agents.ppo import checkpoint as ppo_checkpoint
from brax.training.agents.ppo import networks as ppo_networks
from etils import epath
import jax
import jax.numpy as jp
import numpy as np
import onnx
from onnx import helper
from onnx import numpy_helper
from onnx import TensorProto
import onnxruntime as rt

_CHECKPOINT_PATH = flags.DEFINE_string(
    "checkpoint_path",
    None,
    "A step checkpoint dir (contains ppo_network_config.json), or the"
    " `checkpoints` dir of a run, in which case the latest step is used.",
    required=True,
)
_OUTPUT = flags.DEFINE_string("output", "policy.onnx", "Output .onnx path.")
_OPSET = flags.DEFINE_integer("opset", 11, "ONNX opset (11 matches Isaac Lab).")


def _resolve_step_dir(path: epath.Path) -> epath.Path:
  if (path / "ppo_network_config.json").exists():
    return path
  steps = sorted(
      (p for p in path.iterdir() if p.is_dir() and p.name.isdigit()),
      key=lambda p: int(p.name),
  )
  if not steps:
    raise ValueError(f"No checkpoint step directories found in {path}")
  return steps[-1]


def _load_config(step_dir: epath.Path) -> dict:
  # Read the JSON directly: brax's load_config() fails on configs whose
  # mean_kernel_init_fn is None (the default).
  return json.loads((step_dir / "ppo_network_config.json").read_text())


def _brax_policy(step_dir: epath.Path, config: dict, params):
  """Deterministic Brax inference fn rebuilt from the checkpoint config."""
  net_cfg = config["network_factory_kwargs"]
  network = ppo_networks.make_ppo_networks(
      observation_size={
          k: tuple(v["shape"]) for k, v in config["observation_size"].items()
      },
      action_size=config["action_size"],
      preprocess_observations_fn=(
          running_statistics.normalize
          if config.get("normalize_observations", True)
          else lambda x, y: x
      ),
      policy_hidden_layer_sizes=tuple(net_cfg["policy_hidden_layer_sizes"]),
      value_hidden_layer_sizes=tuple(net_cfg["value_hidden_layer_sizes"]),
      activation=jax.nn.silu,
      policy_obs_key=net_cfg.get("policy_obs_key", "state"),
      value_obs_key=net_cfg.get("value_obs_key", "state"),
      noise_std_type=net_cfg.get("noise_std_type", "scalar"),
      init_noise_std=net_cfg.get("init_noise_std", 1.0),
      state_dependent_std=net_cfg.get("state_dependent_std", False),
  )
  return ppo_networks.make_inference_fn(network)(
      (params[0], params[1]), deterministic=True
  )


def build_onnx(step_dir: epath.Path) -> tuple[onnx.ModelProto, int, int]:
  """Builds the ONNX model; returns (model, obs_size, action_size)."""
  config = _load_config(step_dir)
  params = ppo_checkpoint.load(step_dir)
  normalizer, policy = params[0], params[1]["params"]

  net_cfg = config["network_factory_kwargs"]
  obs_key = net_cfg.get("policy_obs_key", "state")
  activation = net_cfg.get("activation", "swish")
  if activation not in ("silu", "swish"):
    raise ValueError(f"Unsupported activation {activation!r}")
  if net_cfg.get("distribution_type", "tanh_normal") != "tanh_normal":
    raise ValueError("Only the tanh_normal distribution is supported.")
  if net_cfg.get("mean_clip_scale") is not None:
    raise ValueError("mean_clip_scale is not supported.")

  action_size = int(config["action_size"])
  normalize = config.get("normalize_observations", True)

  mean = np.asarray(normalizer.mean[obs_key], np.float32)
  std = np.asarray(normalizer.std[obs_key], np.float32)
  obs_size = mean.shape[0]

  inits, nodes = [], []

  def const(name, value):
    inits.append(numpy_helper.from_array(np.asarray(value), name))
    return name

  x = "obs"
  if normalize:
    nodes.append(helper.make_node("Sub", [x, const("obs_mean", mean)], ["obs_c"]))
    nodes.append(
        helper.make_node("Div", ["obs_c", const("obs_std", std)], ["obs_n"])
    )
    x = "obs_n"

  layers = sorted(policy.keys(), key=lambda k: int(k.split("_")[-1]))
  for i, name in enumerate(layers):
    w = np.asarray(policy[name]["kernel"], np.float32)
    b = np.asarray(policy[name]["bias"], np.float32)
    nodes.append(helper.make_node("MatMul", [x, const(f"{name}_w", w)], [f"{name}_mm"]))
    nodes.append(
        helper.make_node("Add", [f"{name}_mm", const(f"{name}_b", b)], [f"{name}_out"])
    )
    x = f"{name}_out"
    if i < len(layers) - 1:  # silu(x) = x * sigmoid(x)
      nodes.append(helper.make_node("Sigmoid", [x], [f"{name}_sig"]))
      nodes.append(helper.make_node("Mul", [x, f"{name}_sig"], [f"{name}_act"]))
      x = f"{name}_act"

  # Output = [loc, scale]; deterministic action = tanh(loc).
  nodes.append(
      helper.make_node(
          "Slice",
          [
              x,
              const("slice_start", np.array([0], np.int64)),
              const("slice_end", np.array([action_size], np.int64)),
              const("slice_axes", np.array([1], np.int64)),
          ],
          ["loc"],
      )
  )
  nodes.append(helper.make_node("Tanh", ["loc"], ["continuous_actions"]))

  graph = helper.make_graph(
      nodes,
      "brax_ppo_policy",
      [helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, obs_size])],
      [
          helper.make_tensor_value_info(
              "continuous_actions", TensorProto.FLOAT, [1, action_size]
          )
      ],
      initializer=inits,
  )
  model = helper.make_model(
      graph, opset_imports=[helper.make_opsetid("", _OPSET.value)]
  )
  model.ir_version = 7
  onnx.checker.check_model(model)
  return model, obs_size, action_size


def main(argv):
  del argv
  step_dir = _resolve_step_dir(epath.Path(_CHECKPOINT_PATH.value))
  print(f"Checkpoint: {step_dir}")
  model, obs_size, action_size = build_onnx(step_dir)
  onnx.save(model, _OUTPUT.value)
  print(f"Saved {_OUTPUT.value}  (obs {obs_size} -> actions {action_size})")

  # Verify against Brax's own deterministic inference function.
  config = _load_config(step_dir)
  obs_key = config["network_factory_kwargs"].get("policy_obs_key", "state")
  shapes = config["observation_size"]
  policy = _brax_policy(step_dir, config, ppo_checkpoint.load(step_dir))
  sess = rt.InferenceSession(_OUTPUT.value, providers=["CPUExecutionProvider"])
  rng = np.random.default_rng(0)
  max_err = 0.0
  for _ in range(5):
    obs = {
        k: jp.asarray(rng.normal(size=v["shape"]).astype(np.float32))
        for k, v in shapes.items()
    }
    ref, _ = policy(obs, jax.random.PRNGKey(0))
    out = sess.run(
        ["continuous_actions"], {"obs": np.asarray(obs[obs_key])[None]}
    )[0][0]
    max_err = max(max_err, float(np.max(np.abs(np.asarray(ref) - out))))
  print(f"Max |onnx - brax| over 5 random obs: {max_err:.2e}")
  if max_err > 1e-4:
    raise RuntimeError("ONNX export does not match the Brax policy.")


if __name__ == "__main__":
  app.run(main)
