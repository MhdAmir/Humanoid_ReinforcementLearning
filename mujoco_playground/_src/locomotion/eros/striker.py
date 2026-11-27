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
"""EROS striker: chase the ball and kick it into the goal.

Adapted to EROS from Xu et al., "Learning Agile Striker Skills for Humanoid
Soccer Robots from Noisy Sensory Input" (arXiv:2512.06571). Pipeline:

  1. ErosStrikerChase  - teacher (true ball/goal) learns to walk to the ball.
  2. ErosStrikerKick   - teacher continues, learns to kick towards the goal.
  3. learning/train_dagger.py - distil the teacher into a student that only
     sees noisy, delayed, field-of-view-limited ball/goal estimates.
  4. ErosStrikerKick + --policy_obs_key=student_state - fine-tune the student
     with PPO (the paper uses constrained RL, N-P3O, here plain PPO).

Both stages use the same observations, so checkpoints carry over:

* ``state``            teacher policy input (proprio + true ball/goal), 61-D
* ``privileged_state`` critic input, 111-D
* ``student_state``    student input: the last ``history_len`` frames of
                       proprio + perceived ball/goal, oldest first,
                       history_len * 57-D

Actions (14): 12 leg joint offsets from the home pose, then neck (pan) and
head (tilt) targets.

Perception model for the student, per the paper:
* ball position is published every ``ball_period_steps`` control steps with a
  random delay of up to ``max_delay_steps``, and is all zeros (with
  fresh-flag 0) between publishes or when the ball was outside the camera's
  field of view;
* noise std = |relative ball velocity| / c_vel + c_min (metres);
* the goal is given every step (on the real robot from odometry) with noise.

Ball and goal are expressed in the robot's yaw-only heading frame, relative
to the torso (x forward, y left), on the ground plane.
"""

from typing import Any, Dict, Optional, Union

import jax
import jax.numpy as jp
from ml_collections import config_dict
from mujoco import mjx
from mujoco.mjx._src import math
import numpy as np

from mujoco_playground._src import mjx_env
from mujoco_playground._src.locomotion.eros import base as eros_base
from mujoco_playground._src.locomotion.eros import eros_constants as consts
from mujoco_playground._src.locomotion.eros import joystick
from mujoco_playground._src.locomotion.eros import randomize as eros_randomize

NUM_ACTIONS = consts.NUM_LEG_DOFS + 2  # legs + neck + head
FRAME_SIZE = 57  # per-frame student observation size, see _student_frame
TEACHER_SIZE = 61


def default_config() -> config_dict.ConfigDict:
  """Directional-kick stage (stage 2). See chase_config() for stage 1."""
  return config_dict.create(
      stage="kick",
      ctrl_dt=0.02,
      sim_dt=0.002,
      episode_length=1000,  # 20 s
      action_repeat=1,
      action_scale=0.5,
      history_len=50,  # student history, 1 s at 50 Hz
      soft_joint_pos_limit_factor=0.95,
      impl="jax",
      # Warp only: contact budget across ALL parallel envs (16/env x 8192).
      naconmax=16 * 8192,
      naccdmax=8192,
      njmax=96,
      head_config=config_dict.create(
          action_scale=1.0,
          neck_range=[-1.57, 1.57],  # pan, rad (guess, set to the real robot)
          head_range=[-1.2, 0.5],  # tilt, rad, negative looks down (guess)
          default_tilt=-0.5,  # head target for action 0
      ),
      camera_config=config_dict.create(
          half_hfov=0.61,  # 70 deg horizontal FOV (guess)
          half_vfov=0.47,  # 54 deg vertical FOV (guess)
          max_range=5.0,
      ),
      perception_config=config_dict.create(
          ball_period_steps=5,  # 10 Hz ball detections
          max_delay_steps=3,  # up to 60 ms detection latency
          c_vel=20.0,  # noise grows 5 cm per 1 m/s of relative speed
          c_min=0.02,  # 2 cm minimum ball noise
          goal_c_min=0.05,  # goal (odometry) noise
          level=1.0,  # 0 disables student noise
      ),
      field_config=config_dict.create(
          length=9.0,
          width=6.0,
          goal_width=2.6,
          ball_region_x=[-1.5, 3.5],
          ball_region_y=[-2.5, 2.5],
          spawn_radius=[0.5, 1.5],  # robot <-> ball at reset
          respawn_radius=[0.5, 2.0],  # ball <-> robot after goal / out
      ),
      chase_config=config_dict.create(
          speed=0.35,  # m/s commanded towards the ball
          yaw_rate=1.0,  # rad/s max turn rate towards the ball
          yaw_gain=2.0,
          tracking_sigma=0.25,
      ),
      noise_config=config_dict.create(
          level=1.0,
          scales=config_dict.create(
              hip_pos=0.03,
              knee_pos=0.05,
              ankle_pos=0.08,
              head_pos=0.03,
              joint_vel=0.2,
              gravity=0.05,
              linvel=0.1,
              gyro=0.2,
          ),
      ),
      reward_config=config_dict.create(
          scales=config_dict.create(
              # Task rewards (paper Table II; kick-stage weights).
              chase_lin_vel=0.5,
              chase_ang_vel=0.5,
              head_tracking=1.0,
              ball_vel=4.0,
              alive=0.5,
              # Gait shaping (off in the kick stage so the legs are free).
              feet_phase=0.0,
              feet_air_time=0.0,
              # Regularisation (EROS Joystick values).
              lin_vel_z=-2.0,
              ang_vel_xy=-0.15,
              orientation=-1.0,
              torques=-2.5e-5,
              action_rate=-0.01,
              energy=-1.0e-3,
              feet_slip=-0.1,
              termination=-1.0,
              dof_pos_limits=-1.0,
              pose=-0.1,
              joint_deviation_knee=0.0,
          ),
          max_ball_speed=3.0,  # m/s, ball_vel reward cap (paper: 6 for T1)
          max_foot_height=0.1,
          base_height_target=-0.038,
          tracking_sigma=0.5,
      ),
      ball_push_config=config_dict.create(
          enable=True,
          interval_steps=200,  # every 4 s
          magnitude=0.1,  # m/s, uniform per axis
      ),
      push_config=config_dict.create(
          enable=True,
          interval_range=[5.0, 10.0],
          magnitude_range=[0.05, 0.5],
      ),
  )


def chase_config() -> config_dict.ConfigDict:
  """Long-distance ball chasing stage (stage 1)."""
  cfg = default_config()
  cfg.stage = "chase"
  cfg.field_config.spawn_radius = [0.5, 3.0]
  s = cfg.reward_config.scales
  s.chase_lin_vel = 2.0
  s.chase_ang_vel = 2.0
  s.ball_vel = 0.0
  s.feet_phase = 1.0
  s.feet_air_time = 1.0
  s.pose = -0.5
  s.joint_deviation_knee = -0.1
  cfg.ball_push_config.enable = False
  return cfg


# Static ids in scene_mjx_feetonly_striker.xml (checked in Striker._post_init).
BALL_BODY_ID = 22
BALL_GEOM_ID = 54


def domain_randomize(model: mjx.Model, rng: jax.Array):
  """EROS randomisation plus ball mass and friction (paper Sec. III-A)."""
  ball_mass0 = model.body_mass[BALL_BODY_ID]
  model, in_axes = eros_randomize.domain_randomize(model, rng)
  k1, k2 = jax.random.split(rng[0])
  n = rng.shape[0]
  model = model.tree_replace({
      # The EROS randomiser also jitters every body's mass and CoM; give the
      # ball its own mass range and keep its CoM centred so it rolls true.
      "body_mass": model.body_mass.at[:, BALL_BODY_ID].set(
          ball_mass0 * jax.random.uniform(k1, (n,), minval=0.7, maxval=1.3)
      ),
      "body_ipos": model.body_ipos.at[:, BALL_BODY_ID].set(0.0),
      "geom_friction": model.geom_friction.at[:, BALL_GEOM_ID, 0].set(
          jax.random.uniform(k2, (n,), minval=0.4, maxval=1.0)
      ),
  })
  return model, in_axes


def _rot2(v: jax.Array, angle: jax.Array) -> jax.Array:
  c, s = jp.cos(angle), jp.sin(angle)
  return jp.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


def _unit(v: jax.Array) -> jax.Array:
  return v / (jp.linalg.norm(v) + 1e-6)


class Striker(joystick.Joystick):
  """Chase the ball and kick it into the opponent goal at +x."""

  def __init__(
      self,
      config: config_dict.ConfigDict = default_config(),
      config_overrides: Optional[Dict[str, Union[str, int, list[Any]]]] = None,
  ):
    eros_base.ErosEnv.__init__(
        self,
        xml_path=consts.STRIKER_XML.as_posix(),
        config=config,
        config_overrides=config_overrides,
    )
    self._post_init()

  @property
  def action_size(self) -> int:
    return NUM_ACTIONS

  def _post_init(self) -> None:
    super()._post_init()
    m = self._mj_model
    ball_joint = m.joint(consts.BALL_JOINT)
    self._ball_qadr = int(ball_joint.qposadr[0])
    self._ball_dadr = int(ball_joint.dofadr[0])
    self._ball_radius = float(m.geom(consts.BALL_GEOM).size[0])
    if (
        m.body(consts.BALL_BODY).id != BALL_BODY_ID
        or m.geom(consts.BALL_GEOM).id != BALL_GEOM_ID
        or m.geom("floor").id != 0
    ):
      raise ValueError(
          "Striker scene ids changed: update BALL_BODY_ID / BALL_GEOM_ID."
      )

    self._fwd_axis = jp.array(consts.FORWARD_AXIS_BASE, dtype=float)
    self._cam_site = m.site(consts.CAMERA_SITE).id
    self._cam_axes = jp.array([
        consts.CAMERA_FORWARD_AXIS,
        consts.CAMERA_LEFT_AXIS,
        consts.CAMERA_UP_AXIS,
    ])

    # Head joints / actuators.
    self._head_qadr = np.array(
        [m.joint(j).qposadr[0] for j in (consts.NECK_JOINT, consts.HEAD_JOINT)]
    )
    self._head_dadr = np.array(
        [m.joint(j).dofadr[0] for j in (consts.NECK_JOINT, consts.HEAD_JOINT)]
    )
    self._head_act = np.array(
        [m.actuator(j).id for j in (consts.NECK_JOINT, consts.HEAD_JOINT)]
    )
    hc = self._config.head_config
    self._head_default = jp.array([0.0, hc.default_tilt])
    self._head_lo = jp.array([hc.neck_range[0], hc.head_range[0]])
    self._head_hi = jp.array([hc.neck_range[1], hc.head_range[1]])
    self._default_ctrl = self._default_ctrl.at[self._head_act].set(
        self._head_default
    )
    self._qpos_noise_scale = jp.concatenate([
        self._qpos_noise_scale,
        jp.full(2, self._config.noise_config.scales.head_pos),
    ])

    fc = self._config.field_config
    self._goal_xy = jp.array([fc.length / 2, 0.0])

  # -------------------------------------------------------------------------
  # Geometry helpers
  # -------------------------------------------------------------------------

  def _robot_xy(self, data: mjx.Data) -> jax.Array:
    return data.site_xpos[self._imu_site_id][:2]

  def _heading(self, data: mjx.Data) -> tuple[jax.Array, jax.Array]:
    fwd = data.xmat[self._torso_body_id] @ self._fwd_axis
    f = _unit(fwd[:2])
    return f, jp.array([-f[1], f[0]])

  def _to_heading(self, data: mjx.Data, v_xy: jax.Array) -> jax.Array:
    f, l = self._heading(data)
    return jp.array([jp.dot(v_xy, f), jp.dot(v_xy, l)])

  def _ball_xy(self, data: mjx.Data) -> jax.Array:
    return data.qpos[self._ball_qadr : self._ball_qadr + 2]

  def _ball_vel_xy(self, data: mjx.Data) -> jax.Array:
    return data.qvel[self._ball_dadr : self._ball_dadr + 2]

  def _ball_visible(self, data: mjx.Data) -> jax.Array:
    """Is the ball centre inside the head camera's field of view?"""
    cc = self._config.camera_config
    ball = data.qpos[self._ball_qadr : self._ball_qadr + 3]
    rel = data.site_xmat[self._cam_site].T @ (ball - data.site_xpos[self._cam_site])
    fwd, left, up = self._cam_axes @ rel
    return (
        (fwd > 0.05)
        & (jp.abs(jp.arctan2(left, fwd)) < cc.half_hfov)
        & (jp.abs(jp.arctan2(up, fwd)) < cc.half_vfov)
        & (jp.linalg.norm(rel) < cc.max_range)
    )

  def _in_field(self, xy: jax.Array) -> jax.Array:
    fc = self._config.field_config
    return (jp.abs(xy[0]) < fc.length / 2) & (jp.abs(xy[1]) < fc.width / 2)

  def _scored(self, xy: jax.Array) -> jax.Array:
    fc = self._config.field_config
    return (xy[0] > fc.length / 2) & (jp.abs(xy[1]) < fc.goal_width / 2)

  def _place_ball(self, data: mjx.Data, ball_xy: jax.Array) -> mjx.Data:
    a = self._ball_qadr
    qpos = data.qpos.at[a : a + 3].set(
        jp.array([ball_xy[0], ball_xy[1], self._ball_radius])
    )
    qpos = qpos.at[a + 3 : a + 7].set(jp.array([1.0, 0.0, 0.0, 0.0]))
    qvel = data.qvel.at[self._ball_dadr : self._ball_dadr + 6].set(0.0)
    return data.replace(qpos=qpos, qvel=qvel)

  def _sample_near(
      self, rng: jax.Array, center: jax.Array, radius: list[float]
  ) -> jax.Array:
    k1, k2 = jax.random.split(rng)
    ang = jax.random.uniform(k1, minval=-jp.pi, maxval=jp.pi)
    r = jax.random.uniform(k2, minval=radius[0], maxval=radius[1])
    return center + r * jp.array([jp.cos(ang), jp.sin(ang)])

  def _clip_to_ball_region(self, xy: jax.Array) -> jax.Array:
    fc = self._config.field_config
    return jp.array([
        jp.clip(xy[0], fc.ball_region_x[0], fc.ball_region_x[1]),
        jp.clip(xy[1], fc.ball_region_y[0], fc.ball_region_y[1]),
    ])

  # -------------------------------------------------------------------------
  # Reset
  # -------------------------------------------------------------------------

  def reset(self, rng: jax.Array) -> mjx_env.State:
    fc = self._config.field_config
    qpos = self._init_q
    qvel = jp.zeros(self.mjx_model.nv)

    # Ball uniformly in the front part of the field; robot on an annulus
    # around it with a random heading.
    rng, k1, k2, k3, k4 = jax.random.split(rng, 5)
    ball_xy = jp.array([
        jax.random.uniform(
            k1, minval=fc.ball_region_x[0], maxval=fc.ball_region_x[1]
        ),
        jax.random.uniform(
            k2, minval=fc.ball_region_y[0], maxval=fc.ball_region_y[1]
        ),
    ])
    robot_xy = self._sample_near(k3, ball_xy, fc.spawn_radius)
    yaw = jax.random.uniform(k4, (1,), minval=-jp.pi, maxval=jp.pi)
    qpos = qpos.at[3:7].set(
        math.quat_mul(
            qpos[3:7], math.axis_angle_to_quat(jp.array([0, 0, 1]), yaw)
        )
    )

    rng, key = jax.random.split(rng)
    scale = jax.random.uniform(
        key, (consts.NUM_LEG_DOFS,), minval=0.5, maxval=1.5
    )
    qpos = qpos.at[self._leg_qpos_adr].set(qpos[self._leg_qpos_adr] * scale)
    qpos = qpos.at[self._head_qadr].set(self._head_default)
    rng, key = jax.random.split(rng)
    qvel = qvel.at[0:6].set(
        jax.random.uniform(key, (6,), minval=-0.3, maxval=0.3)
    )

    data = mjx_env.make_data(
        self.mj_model,
        qpos=qpos,
        qvel=qvel,
        ctrl=self._default_ctrl,
        impl=self.mjx_model.impl.value,
        naconmax=self._config.naconmax,
        naccdmax=self._config.naccdmax,
        njmax=self._config.njmax,
    )
    data = mjx.forward(self.mjx_model, data)
    # Shift the base so the torso (IMU) is at robot_xy, then place the ball.
    shift = robot_xy - self._robot_xy(data)
    data = data.replace(qpos=data.qpos.at[0:2].add(shift))
    data = mjx.forward(self.mjx_model, self._place_ball(data, ball_xy))

    rng, key = jax.random.split(rng)
    gait_freq = jax.random.uniform(key, (1,), minval=1.25, maxval=1.5)
    rng, k_push, k_ball = jax.random.split(rng, 3)
    push_interval = jax.random.uniform(
        k_push,
        minval=self._config.push_config.interval_range[0],
        maxval=self._config.push_config.interval_range[1],
    )

    pc = self._config.perception_config
    info = {
        "rng": rng,
        "step": 0,
        "last_act": jp.zeros(NUM_ACTIONS),
        "last_last_act": jp.zeros(NUM_ACTIONS),
        "motor_targets": jp.zeros(NUM_ACTIONS),
        "feet_air_time": jp.zeros(2),
        "last_contact": jp.zeros(2, dtype=bool),
        "swing_peak": jp.zeros(2),
        "phase_dt": 2 * jp.pi * self.dt * gait_freq,
        "phase": jp.array([0, jp.pi]),
        "push": jp.zeros(2),
        "push_step": 0,
        "push_interval_steps": jp.round(push_interval / self.dt).astype(
            jp.int32
        ),
        # Perception: recent true ball observations [x, y, visible], newest
        # first, and the countdown to the next detection.
        "ball_buf": jp.zeros((pc.max_delay_steps + 1, 3)),
        "ball_timer": jax.random.randint(k_ball, (), 0, pc.ball_period_steps),
        "hist": jp.zeros((self._config.history_len, FRAME_SIZE)),
        "goals": 0,
        "outs": 0,
    }
    metrics = {f"reward/{k}": jp.zeros(()) for k in self._config.reward_config.scales.keys()}
    metrics.update({
        "goals": jp.zeros(()),
        "outs": jp.zeros(()),
        "ball_visible": jp.zeros(()),
        "ball_speed_to_goal": jp.zeros(()),
        "dist_to_ball": jp.zeros(()),
    })

    contact = self._get_feet_contact(data)
    obs = self._get_obs(data, info, contact)
    reward, done = jp.zeros(2)
    return mjx_env.State(data, obs, reward, done, metrics, info)

  # -------------------------------------------------------------------------
  # Step
  # -------------------------------------------------------------------------

  def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
    info = state.info
    data = state.data

    # Robot push (paper: external pushes on the body).
    info["rng"], k1, k2 = jax.random.split(info["rng"], 3)
    theta = jax.random.uniform(k1, maxval=2 * jp.pi)
    mag = jax.random.uniform(
        k2,
        minval=self._config.push_config.magnitude_range[0],
        maxval=self._config.push_config.magnitude_range[1],
    )
    push = jp.array([jp.cos(theta), jp.sin(theta)]) * mag
    push *= jp.mod(info["push_step"] + 1, info["push_interval_steps"]) == 0
    push *= self._config.push_config.enable
    qvel = data.qvel.at[:2].add(push)

    # Ball push every few seconds (paper: +-0.1 m/s per axis).
    bp = self._config.ball_push_config
    info["rng"], k3 = jax.random.split(info["rng"])
    ball_kick = jax.random.uniform(k3, (2,), minval=-bp.magnitude, maxval=bp.magnitude)
    ball_kick *= jp.mod(info["step"] + 1, bp.interval_steps) == 0
    ball_kick *= bp.enable
    qvel = qvel.at[self._ball_dadr : self._ball_dadr + 2].add(ball_kick)
    data = data.replace(qvel=qvel)

    # Actions -> joint targets.
    leg_targets = self._default_pose + action[: consts.NUM_LEG_DOFS] * self._config.action_scale
    head_targets = jp.clip(
        self._head_default
        + action[consts.NUM_LEG_DOFS :] * self._config.head_config.action_scale,
        self._head_lo,
        self._head_hi,
    )
    ctrl = self._default_ctrl.at[: consts.NUM_LEG_DOFS].set(leg_targets)
    ctrl = ctrl.at[self._head_act].set(head_targets)
    data = mjx_env.step(self.mjx_model, data, ctrl, self.n_substeps)
    info["motor_targets"] = jp.concatenate([leg_targets, head_targets])

    contact = self._get_feet_contact(data)
    contact_filt = contact | info["last_contact"]
    first_contact = (info["feet_air_time"] > 0.0) * contact_filt
    info["feet_air_time"] += self.dt
    p_fz = data.site_xpos[self._feet_site_id][..., -1]
    info["swing_peak"] = jp.maximum(info["swing_peak"], p_fz)

    done = self._get_termination(data)
    rewards = self._get_reward(data, action, info, done, first_contact, contact)
    rewards = {
        k: v * self._config.reward_config.scales[k] for k, v in rewards.items()
    }
    reward = jp.clip(sum(rewards.values()) * self.dt, 0.0, 10000.0)

    ball_xy = self._ball_xy(data)
    robot_xy = self._robot_xy(data)
    state.metrics["ball_speed_to_goal"] = jp.dot(
        self._ball_vel_xy(data), _unit(self._goal_xy - ball_xy)
    )
    state.metrics["dist_to_ball"] = jp.linalg.norm(ball_xy - robot_xy)
    state.metrics["ball_visible"] = self._ball_visible(data).astype(float)

    # Goal scored or ball out of the field: new ball near the robot.
    scored = self._scored(ball_xy)
    out = ~self._in_field(ball_xy) & ~scored
    info["rng"], k4 = jax.random.split(info["rng"])
    new_ball = self._clip_to_ball_region(
        self._sample_near(k4, robot_xy, self._config.field_config.respawn_radius)
    )
    respawned = self._place_ball(data, new_ball)
    reset_ball = scored | out
    data = data.replace(
        qpos=jp.where(reset_ball, respawned.qpos, data.qpos),
        qvel=jp.where(reset_ball, respawned.qvel, data.qvel),
    )
    info["goals"] += scored.astype(jp.int32)
    info["outs"] += out.astype(jp.int32)
    state.metrics["goals"] = info["goals"].astype(float)
    state.metrics["outs"] = info["outs"].astype(float)

    # Obs use the pre-update last_act / phase, like Joystick.
    obs = self._get_obs(data, info, contact)

    info["push"] = push
    info["push_step"] += 1
    info["step"] += 1
    phase_tp1 = info["phase"] + info["phase_dt"]
    info["phase"] = jp.fmod(phase_tp1 + jp.pi, 2 * jp.pi) - jp.pi
    info["last_last_act"] = info["last_act"]
    info["last_act"] = action
    info["feet_air_time"] *= ~contact
    info["last_contact"] = contact
    info["swing_peak"] *= ~contact
    for k, v in rewards.items():
      state.metrics[f"reward/{k}"] = v

    done = done.astype(reward.dtype)
    return state.replace(data=data, obs=obs, reward=reward, done=done)

  # -------------------------------------------------------------------------
  # Observation
  # -------------------------------------------------------------------------

  def _proprio(self, data: mjx.Data, info: dict[str, Any]) -> tuple[jax.Array, jax.Array]:
    """(noisy, clean) proprioception: gyro, gravity, joints, vel, act, phase."""
    ns = self._config.noise_config

    def normal(x, scale):
      info["rng"], key = jax.random.split(info["rng"])
      return x + jax.random.normal(key, x.shape) * ns.level * scale

    gyro = self.get_gyro(data)
    gravity = data.site_xmat[self._imu_site_id].T @ jp.array([0, 0, -1])
    q_adr = np.concatenate([self._leg_qpos_adr, self._head_qadr])
    d_adr = np.concatenate([self._leg_dof_adr, self._head_dadr])
    q0 = jp.concatenate([self._default_pose, self._head_default])
    q = data.qpos[q_adr]
    dq = data.qvel[d_adr]
    info["rng"], key = jax.random.split(info["rng"])
    q_noisy = q + (2 * jax.random.uniform(key, q.shape) - 1) * ns.level * self._qpos_noise_scale
    phase = jp.concatenate([jp.cos(info["phase"]), jp.sin(info["phase"])])
    noisy = jp.hstack([
        normal(gyro, ns.scales.gyro),  # 3
        normal(gravity, ns.scales.gravity),  # 3
        q_noisy - q0,  # 14
        normal(dq, ns.scales.joint_vel),  # 14
        info["last_act"],  # 14
        phase,  # 4
    ])  # 52
    clean = jp.hstack([gyro, gravity, q - q0, dq])
    return noisy, clean

  def _perceive_ball(
      self, data: mjx.Data, info: dict[str, Any], ball_h: jax.Array,
      rel_speed: jax.Array,
  ) -> jax.Array:
    """Student ball observation [x, y, fresh] (zeros when not fresh)."""
    pc = self._config.perception_config
    visible = self._ball_visible(data).astype(float)
    buf = jp.roll(info["ball_buf"], 1, axis=0).at[0].set(
        jp.concatenate([ball_h, visible[None]])
    )
    info["ball_buf"] = buf
    info["rng"], k_delay, k_noise = jax.random.split(info["rng"], 3)
    delay = jax.random.randint(k_delay, (), 0, pc.max_delay_steps + 1)
    meas = buf[delay]
    publish = info["ball_timer"] <= 0
    info["ball_timer"] = jp.where(
        publish, pc.ball_period_steps - 1, info["ball_timer"] - 1
    )
    fresh = publish & (meas[2] > 0.5)
    sigma = (rel_speed / pc.c_vel + pc.c_min) * pc.level
    pos = meas[:2] + sigma * jax.random.normal(k_noise, (2,))
    return jp.where(fresh, jp.concatenate([pos, jp.ones(1)]), jp.zeros(3))

  def _get_obs(
      self, data: mjx.Data, info: dict[str, Any], contact: jax.Array
  ) -> mjx_env.Observation:
    pc = self._config.perception_config
    proprio, proprio_clean = self._proprio(data, info)

    robot_xy = self._robot_xy(data)
    ball_h = self._to_heading(data, self._ball_xy(data) - robot_xy)
    goal_h = self._to_heading(data, self._goal_xy - robot_xy)
    base_vel = self.get_global_linvel(data)[:2]
    ball_vel = self._ball_vel_xy(data)
    ball_vel_h = self._to_heading(data, ball_vel)
    visible = self._ball_visible(data).astype(float)

    # Student frame: proprio + perceived ball + noisy goal.
    ball_obs = self._perceive_ball(
        data, info, ball_h, jp.linalg.norm(ball_vel - base_vel)
    )
    info["rng"], k_goal = jax.random.split(info["rng"])
    goal_sigma = (jp.linalg.norm(base_vel) / pc.c_vel + pc.goal_c_min) * pc.level
    goal_obs = goal_h + goal_sigma * jax.random.normal(k_goal, (2,))
    frame = jp.hstack([proprio, ball_obs, goal_obs])  # 57
    hist = jp.roll(info["hist"], -1, axis=0).at[-1].set(frame)
    info["hist"] = hist

    teacher = jp.hstack([
        proprio,  # 52
        ball_h,  # 2
        goal_h,  # 2
        ball_vel_h,  # 2
        visible,  # 1
        self._to_heading(data, base_vel),  # 2
    ])  # 61

    privileged = jp.hstack([
        teacher,
        proprio_clean,  # 34
        self.get_accelerometer(data),  # 3
        self.get_global_angvel(data),  # 3
        data.qpos[2],  # 1
        contact,  # 2
        info["feet_air_time"],  # 2
        data.site_xpos[self._feet_site_id][..., -1],  # 2
        data.qpos[self._ball_qadr + 2],  # 1
        info["push"],  # 2
    ])

    return {
        "state": teacher,
        "privileged_state": privileged,
        "student_state": hist.reshape(-1),
    }

  # -------------------------------------------------------------------------
  # Reward
  # -------------------------------------------------------------------------

  def _get_reward(
      self,
      data: mjx.Data,
      action: jax.Array,
      info: dict[str, Any],
      done: jax.Array,
      first_contact: jax.Array,
      contact: jax.Array,
  ) -> dict[str, jax.Array]:
    rc = self._config.reward_config
    cc = self._config.chase_config
    robot_xy = self._robot_xy(data)
    ball_xy = self._ball_xy(data)
    f, l = self._heading(data)

    # Chase: velocity towards the ball, turn towards it (paper Sec. III-A).
    r_rb = _unit(ball_xy - robot_xy)
    v = self.get_global_linvel(data)[:2]
    v_target = cc.speed * r_rb
    theta = jp.arctan2(jp.dot(r_rb, l), jp.dot(r_rb, f))
    w_target = jp.clip(cc.yaw_gain * theta, -cc.yaw_rate, cc.yaw_rate)
    w = self.get_global_angvel(data)[2]

    # Kick: ball velocity towards the goal (paper Eq. 2, capped).
    d_goal = _unit(self._goal_xy - ball_xy)
    ball_vel = jp.minimum(
        jp.dot(self._ball_vel_xy(data), d_goal), rc.max_ball_speed
    )

    legs_q = data.qpos[self._leg_qpos_adr]
    legs_dq = data.qvel[self._leg_dof_adr]
    leg_force = data.actuator_force[: consts.NUM_LEG_DOFS]
    walking = jp.ones(3)  # feet rewards are only paid for non-zero commands
    return {
        "chase_lin_vel": jp.exp(
            -jp.sum(jp.square(v_target - v)) / cc.tracking_sigma
        ),
        "chase_ang_vel": jp.exp(-jp.square(w_target - w) / cc.tracking_sigma),
        "head_tracking": self._ball_visible(data).astype(float),
        "ball_vel": ball_vel,
        "alive": jp.array(1.0),
        "feet_phase": self._reward_feet_phase(
            data, info["phase"], rc.max_foot_height, walking
        ),
        "feet_air_time": self._reward_feet_air_time(
            info["feet_air_time"], first_contact, walking
        ),
        "lin_vel_z": self._cost_lin_vel_z(self.get_global_linvel(data)),
        "ang_vel_xy": self._cost_ang_vel_xy(self.get_global_angvel(data)),
        "orientation": self._cost_orientation(self.get_gravity(data)),
        "torques": self._cost_torques(leg_force),
        "action_rate": self._cost_action_rate(
            action, info["last_act"], info["last_last_act"]
        ),
        "energy": self._cost_energy(legs_dq, leg_force),
        "feet_slip": self._cost_feet_slip(data, contact),
        "termination": self._cost_termination(done),
        "dof_pos_limits": self._cost_joint_pos_limits(legs_q),
        "pose": self._cost_pose(legs_q),
        "joint_deviation_knee": self._cost_joint_deviation_knee(legs_q),
    }
