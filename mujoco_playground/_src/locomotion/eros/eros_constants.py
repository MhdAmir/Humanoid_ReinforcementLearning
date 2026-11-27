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
"""Constants for the EROS humanoid robot."""

from etils import epath

from mujoco_playground._src import mjx_env

ROOT_PATH = mjx_env.ROOT_PATH / "locomotion" / "eros"

FEET_ONLY_FLAT_TERRAIN_XML = (
    ROOT_PATH / "xmls" / "scene_mjx_feetonly_flat_terrain.xml"
)
FEET_ONLY_ROUGH_TERRAIN_XML = (
    ROOT_PATH / "xmls" / "scene_mjx_feetonly_rough_terrain.xml"
)


STRIKER_XML = ROOT_PATH / "xmls" / "scene_mjx_feetonly_striker.xml"


def task_to_xml(task_name: str) -> epath.Path:
  return {
      "flat_terrain": FEET_ONLY_FLAT_TERRAIN_XML,
      "rough_terrain": FEET_ONLY_ROUGH_TERRAIN_XML,
  }[task_name]


# ---------------------------------------------------------------------------
# Foot geometry names (for contact detection with the floor).
# The EROS ankle-roll geoms are the only collision-enabled geoms on the feet.
# ---------------------------------------------------------------------------
LEFT_FEET_GEOMS = [
    "l_ankle_roll_geom",  # box geom on l_ankle_roll_link (contype=1)
]

RIGHT_FEET_GEOMS = [
    "r_ankle_roll_geom",  # box geom on r_ankle_roll_link (contype=1)
]

FEET_GEOMS = LEFT_FEET_GEOMS + RIGHT_FEET_GEOMS

# Contact sensors (xmls/sensor.xml) reporting foot-floor contact, in the
# same left/right order as FEET_GEOMS.
FEET_FLOOR_SENSORS = [
    "l_foot_floor_found",
    "r_foot_floor_found",
]

# ---------------------------------------------------------------------------
# Sites used for foot position tracking.
# These must exist in the XML (we reference them for site_xpos queries).
# ---------------------------------------------------------------------------
FEET_SITES = [
    "l_foot",
    "r_foot",
]

# ---------------------------------------------------------------------------
# Root body name.
# ---------------------------------------------------------------------------
ROOT_BODY = "base_link"

# Robot forward direction expressed in the ROOT_BODY frame. EROS faces -y of
# base_link (knees bend towards -y, left foot is at +x).
FORWARD_AXIS_BASE = (0.0, -1.0, 0.0)

# Ball (striker scene only).
BALL_JOINT = "ball"
BALL_GEOM = "ball"
BALL_BODY = "ball"

# Head: neck pans about world z, head tilts (positive = look up).
NECK_JOINT = "neck"
HEAD_JOINT = "head"
CAMERA_SITE = "camera"
# Camera axes expressed in the camera site frame (see eros_mjx_feetonly.xml).
CAMERA_FORWARD_AXIS = (0.0, 1.0, 0.0)
CAMERA_LEFT_AXIS = (0.0, 0.0, -1.0)
CAMERA_UP_AXIS = (-1.0, 0.0, 0.0)

# ---------------------------------------------------------------------------
# IMU sensor names (all defined on the "imu" site in the XML).
# EROS only exposes IMU sensors — no dedicated foot sensors.
# ---------------------------------------------------------------------------
GRAVITY_SENSOR = "upvector"           # framezaxis → up-vector in world frame
GLOBAL_LINVEL_SENSOR = "global_linvel"  # framelinvel → linear vel in world frame
GLOBAL_ANGVEL_SENSOR = "global_angvel"  # frameangvel → angular vel in world frame
LOCAL_LINVEL_SENSOR = "local_linvel"   # velocimeter → linear vel in body frame
ACCELEROMETER_SENSOR = "accelerometer"
GYRO_SENSOR = "gyro"

# ---------------------------------------------------------------------------
# Leg joint names (right leg first, then left leg).
# Used to query self._leg_qpos_adr and self._leg_dof_adr by joint names.
# ---------------------------------------------------------------------------
LEG_JOINT_NAMES = [
    "r_hip_yaw",
    "r_hip_roll",
    "r_hip_pitch",
    "r_knee_pitch",
    "r_ankle_pitch",
    "r_ankle_roll",
    "l_hip_yaw",
    "l_hip_roll",
    "l_hip_pitch",
    "l_knee_pitch",
    "l_ankle_pitch",
    "l_ankle_roll",
]

# Number of leg DOFs controlled by the policy (arm/head joints are excluded).
NUM_LEG_DOFS = 12
