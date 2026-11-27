# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Locomotion environments."""

import functools
from typing import Any, Callable, Dict, Optional, Tuple, Type, Union

import jax
from ml_collections import config_dict
from mujoco import mjx

from mujoco_playground._src import mjx_env
from mujoco_playground._src.locomotion.eros import joystick as eros_joystick
from mujoco_playground._src.locomotion.eros import striker as eros_striker
from mujoco_playground._src.locomotion.eros import randomize as eros_randomize


_envs = {
    "ErosJoystickFlatTerrain": functools.partial(
        eros_joystick.Joystick, task="flat_terrain"
    ),
    "ErosJoystickRoughTerrain": functools.partial(
        eros_joystick.Joystick, task="rough_terrain"
    ),
    # Striker pipeline (see eros/striker.py): stage 1 chase, stage 2 kick.
    "ErosStrikerChase": eros_striker.Striker,
    "ErosStrikerKick": eros_striker.Striker,
}

_cfgs = {
    "ErosJoystickFlatTerrain": eros_joystick.default_config,
    "ErosJoystickRoughTerrain": eros_joystick.default_config,
    "ErosStrikerChase": eros_striker.chase_config,
    "ErosStrikerKick": eros_striker.default_config,
}

_randomizer = {
    "ErosJoystickFlatTerrain": eros_randomize.domain_randomize,
    "ErosJoystickRoughTerrain": eros_randomize.domain_randomize,
    "ErosStrikerChase": eros_striker.domain_randomize,
    "ErosStrikerKick": eros_striker.domain_randomize,
}


def __getattr__(name):
  if name == "ALL_ENVS":
    return tuple(_envs.keys())
  raise AttributeError(f"module '{__name__}' has no attribute '{name}'")


def register_environment(
    env_name: str,
    env_class: Type[mjx_env.MjxEnv],
    cfg_class: Callable[[], config_dict.ConfigDict],
) -> None:
  """Register a new environment.

  Args:
      env_name: The name of the environment.
      env_class: The environment class.
      cfg_class: The default configuration.
  """
  _envs[env_name] = env_class  # pyrefly: ignore[unsupported-operation]
  _cfgs[env_name] = cfg_class


def get_default_config(env_name: str) -> config_dict.ConfigDict:
  """Get the default configuration for an environment."""
  if env_name not in _cfgs:
    raise ValueError(
        f"Env '{env_name}' not found in default configs. Available configs:"
        f" {list(_cfgs.keys())}"
    )
  return _cfgs[env_name]()


def load(
    env_name: str,
    config: Optional[config_dict.ConfigDict] = None,
    config_overrides: Optional[Dict[str, Union[str, int, list[Any]]]] = None,
) -> mjx_env.MjxEnv:
  """Get an environment instance with the given configuration.

  Args:
      env_name: The name of the environment.
      config: The configuration to use. If not provided, the default
        configuration is used.
      config_overrides: A dictionary of overrides for the configuration.

  Returns:
      An instance of the environment.
  """
  if env_name not in _envs:
    raise ValueError(
        f"Env '{env_name}' not found. Available envs: {_cfgs.keys()}"
    )
  config = config or get_default_config(env_name)
  return _envs[env_name](config=config, config_overrides=config_overrides)


def get_domain_randomizer(
    env_name: str,
) -> Optional[Callable[[mjx.Model, jax.Array], Tuple[mjx.Model, mjx.Model]]]:
  """Get the default domain randomizer for an environment."""
  if env_name not in _randomizer:
    print(
        f"Env '{env_name}' does not have a domain randomizer in the locomotion"
        " registry."
    )
    return None
  return _randomizer[env_name]
