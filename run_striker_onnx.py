"""
Run an EROS striker ONNX policy (teacher or student) in the MuJoCo viewer.

Usage:
    python run_striker_onnx.py eros_striker_student.onnx
    python run_striker_onnx.py eros_striker_teacher.onnx
    python run_striker_onnx.py policy.onnx --headless 60     # no GUI, stats

The policy type is detected from its input size: 61 = teacher (true ball and
goal), history_len * 57 = student (perceived ball/goal history). The student's
inputs go through the same perception model as in training (10 Hz detections,
random delay, camera field of view, noise; --no_noise turns the noise off).

Simulation uses native MuJoCo so it runs in real time. The env is only used for
its model and constants; observations are rebuilt in NumPy following
eros/striker.py (proprioceptive noise is left out).

Control window: "New ball" drops the ball somewhere near the robot, "Reset"
resets the robot. A goal or a ball leaving the field also respawns the ball.
"""
import argparse
import os
import sys
import threading
import time

import mujoco
import mujoco.viewer
import numpy as np
import onnxruntime as rt

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from mujoco_playground._src import registry  # noqa: E402
from mujoco_playground._src.locomotion.eros import striker  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("policy")
parser.add_argument("--env", default="ErosStrikerKick")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--no_noise", action="store_true", help="Perfect (but still 10 Hz, FOV-limited) ball/goal perception.")
parser.add_argument("--headless", type=float, default=0.0, help="Run N seconds without GUI and print stats.")
args = parser.parse_args()

rng = np.random.default_rng(args.seed)
ui = {"new_ball": False, "reset": False}

# ── Env constants ─────────────────────────────────────────────────────────────
env = registry.load(args.env)
cfg = env._config
m = env.mj_model
d = mujoco.MjData(m)
fc, pc, cc, hc = cfg.field_config, cfg.perception_config, cfg.camera_config, cfg.head_config
noise_level = 0.0 if args.no_noise else pc.level

ctrl_dt, n_sub = env.dt, env.n_substeps
q_adr = np.concatenate([np.asarray(env._leg_qpos_adr), env._head_qadr])
d_adr = np.concatenate([np.asarray(env._leg_dof_adr), env._head_dadr])
leg_pose = np.asarray(env._default_pose)
head_default = np.asarray(env._head_default)
q0 = np.concatenate([leg_pose, head_default])
head_lo, head_hi = np.asarray(env._head_lo), np.asarray(env._head_hi)
default_ctrl = np.asarray(env._default_ctrl)
head_act = env._head_act
n_leg = leg_pose.shape[0]
n_act = striker.NUM_ACTIONS
imu_id, torso_id, cam_id = env._imu_site_id, env._torso_body_id, env._cam_site
cam_axes = np.asarray(env._cam_axes)
bq, bv, br = env._ball_qadr, env._ball_dadr, env._ball_radius
fwd_axis = np.asarray(env._fwd_axis)
goal_xy = np.asarray(env._goal_xy)
home_qpos = np.asarray(env._init_q)
H = cfg.history_len
phase_dt = 2 * np.pi * ctrl_dt * 1.375  # middle of the training range

sess = rt.InferenceSession(args.policy, providers=["CPUExecutionProvider"])
obs_dim = sess.get_inputs()[0].shape[1]
if obs_dim == striker.TEACHER_SIZE:
    mode = "teacher"
elif obs_dim == H * striker.FRAME_SIZE:
    mode = "student"
else:
    sys.exit(f"Policy input size {obs_dim} is neither teacher ({striker.TEACHER_SIZE}) nor student ({H * striker.FRAME_SIZE}).")
print(f"Policy: {args.policy} ({mode})")


def sensor(name):
    i = m.sensor(name).id
    return d.sensordata[m.sensor_adr[i]:m.sensor_adr[i] + m.sensor_dim[i]]


def unit(v):
    return v / (np.linalg.norm(v) + 1e-6)


def heading():
    f = unit((d.xmat[torso_id].reshape(3, 3) @ fwd_axis)[:2])
    return f, np.array([-f[1], f[0]])


def to_heading(v):
    f, l = heading()
    return np.array([v @ f, v @ l])


def robot_xy():
    return d.site_xpos[imu_id][:2].copy()


def global_linvel():
    return sensor("global_linvel")


def ball_visible():
    rel = d.site_xmat[cam_id].reshape(3, 3).T @ (d.qpos[bq:bq + 3] - d.site_xpos[cam_id])
    fwd, left, up = cam_axes @ rel
    return bool(fwd > 0.05 and abs(np.arctan2(left, fwd)) < cc.half_hfov
                and abs(np.arctan2(up, fwd)) < cc.half_vfov and np.linalg.norm(rel) < cc.max_range)


def place_ball(xy):
    d.qpos[bq:bq + 3] = [xy[0], xy[1], br]
    d.qpos[bq + 3:bq + 7] = [1, 0, 0, 0]
    d.qvel[bv:bv + 6] = 0


def ball_near_robot():
    ang = rng.uniform(-np.pi, np.pi)
    r = rng.uniform(*fc.respawn_radius)
    xy = robot_xy() + r * np.array([np.cos(ang), np.sin(ang)])
    return np.clip(xy, [fc.ball_region_x[0], fc.ball_region_y[0]], [fc.ball_region_x[1], fc.ball_region_y[1]])


def reset():
    global last_act, phase, ball_buf, ball_timer, hist
    mujoco.mj_resetData(m, d)
    d.qpos[:] = home_qpos
    d.qpos[q_adr[n_leg:]] = head_default
    d.ctrl[:] = default_ctrl
    mujoco.mj_forward(m, d)
    place_ball(ball_near_robot())
    mujoco.mj_forward(m, d)
    last_act = np.zeros(n_act)
    phase = np.array([0.0, np.pi])
    ball_buf = np.zeros((pc.max_delay_steps + 1, 3))
    ball_timer = int(rng.integers(0, pc.ball_period_steps))
    hist = np.zeros((H, striker.FRAME_SIZE))


def get_obs():
    """Builds the policy input and advances the perception state (as in env)."""
    global ball_buf, ball_timer, hist
    gravity = d.site_xmat[imu_id].reshape(3, 3).T @ np.array([0.0, 0.0, -1.0])
    proprio = np.concatenate([sensor("gyro"), gravity, d.qpos[q_adr] - q0, d.qvel[d_adr],
                              last_act, np.cos(phase), np.sin(phase)])
    rxy = robot_xy()
    ball_h = to_heading(d.qpos[bq:bq + 2] - rxy)
    goal_h = to_heading(goal_xy - rxy)
    base_vel = global_linvel()[:2]
    ball_vel = d.qvel[bv:bv + 2]
    visible = float(ball_visible())

    # Perceived ball: 10 Hz, random delay, FOV, velocity-dependent noise.
    ball_buf = np.roll(ball_buf, 1, axis=0)
    ball_buf[0] = [ball_h[0], ball_h[1], visible]
    meas = ball_buf[rng.integers(0, pc.max_delay_steps + 1)]
    publish = ball_timer <= 0
    ball_timer = pc.ball_period_steps - 1 if publish else ball_timer - 1
    if publish and meas[2] > 0.5:
        sigma = (np.linalg.norm(ball_vel - base_vel) / pc.c_vel + pc.c_min) * noise_level
        ball_obs = np.array([*(meas[:2] + sigma * rng.normal(size=2)), 1.0])
    else:
        ball_obs = np.zeros(3)
    goal_sigma = (np.linalg.norm(base_vel) / pc.c_vel + pc.goal_c_min) * noise_level
    goal_obs = goal_h + goal_sigma * rng.normal(size=2)
    hist = np.roll(hist, -1, axis=0)
    hist[-1] = np.concatenate([proprio, ball_obs, goal_obs])

    if mode == "student":
        return hist.reshape(-1).astype(np.float32)
    return np.concatenate([proprio, ball_h, goal_h, to_heading(ball_vel), [visible],
                           to_heading(base_vel)]).astype(np.float32)


def control_step():
    """One policy step. Returns 'goal', 'out' or None."""
    global last_act, phase, obs
    action = sess.run(["continuous_actions"], {"obs": obs[None]})[0][0]
    ctrl = default_ctrl.copy()
    ctrl[:n_leg] = leg_pose + action[:n_leg] * cfg.action_scale
    ctrl[head_act] = np.clip(head_default + action[n_leg:] * hc.action_scale, head_lo, head_hi)
    d.ctrl[:] = ctrl
    mujoco.mj_step(m, d, nstep=n_sub)
    bxy = d.qpos[bq:bq + 2]
    event = None
    if bxy[0] > fc.length / 2 and abs(bxy[1]) < fc.goal_width / 2:
        event = "goal"
    elif abs(bxy[0]) > fc.length / 2 or abs(bxy[1]) > fc.width / 2:
        event = "out"
    if event or ui["new_ball"]:
        ui["new_ball"] = False
        place_ball(ball_near_robot())
    obs = get_obs()                       # env builds obs before updating info
    last_act = action
    phase = np.fmod(phase + phase_dt + np.pi, 2 * np.pi) - np.pi
    return event


def fallen():
    return sensor("upvector")[-1] < 0.0 or np.isnan(d.qpos).any()


reset()
obs = get_obs()

if args.headless:
    n = int(args.headless / ctrl_dt)
    goals = outs = falls = 0
    visible_steps = 0
    t0 = time.perf_counter()
    for _ in range(n):
        ev = control_step()
        goals += ev == "goal"
        outs += ev == "out"
        visible_steps += ball_visible()
        if fallen():
            falls += 1
            reset()
            obs = get_obs()
    print(f"[{mode}] sim={args.headless:.0f}s wall={time.perf_counter() - t0:.1f}s goals={goals} "
          f"out_of_field={outs} falls={falls} ball_in_view={visible_steps / n:.0%}")
    sys.exit(0)


def control_window():
    import tkinter as tk
    root = tk.Tk()
    root.title("Striker control")
    tk.Button(root, text="New ball", width=14, command=lambda: ui.__setitem__("new_ball", True)).grid(row=0, column=0, padx=6, pady=8)
    tk.Button(root, text="Reset robot", width=14, command=lambda: ui.__setitem__("reset", True)).grid(row=0, column=1, padx=6, pady=8)
    root.mainloop()


threading.Thread(target=control_window, daemon=True).start()

goals = 0
with mujoco.viewer.launch_passive(m, d) as viewer:
    viewer.cam.distance = 3.0
    viewer.cam.elevation = -25
    while viewer.is_running():
        t0 = time.time()
        if control_step() == "goal":
            goals += 1
            print(f"GOAL! ({goals})")
        if fallen() or ui["reset"]:
            ui["reset"] = False
            reset()
            obs = get_obs()
        viewer.cam.lookat[:] = d.site_xpos[imu_id]
        viewer.sync()
        wait = ctrl_dt - (time.time() - t0)
        if wait > 0:
            time.sleep(wait)
