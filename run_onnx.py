"""
Run ONNX policy in real-time MuJoCo viewer with live command sliders.
Usage:
    python run_onnx.py [policy.onnx] [env_name] [--x X] [--y Y] [--yaw YAW]
    python run_onnx.py --headless 20      # no GUI, simulate 20 s, print stats

The simulation runs on native MuJoCo (mujoco.mj_step), not MJX: for a single
robot MJX on GPU is ~7x slower than real time. The playground env is only used
for its model and constants; the 49-D policy observation is rebuilt in NumPy
exactly like Joystick._get_obs (without sensor noise).

Defaults:
    policy   : eros_policy.onnx (same folder)
    env_name : ErosJoystickFlatTerrain
    command  : x=0.0  y=-1.0  yaw=0.0
"""
import sys
import os
import time
import argparse
import threading
import tkinter as tk

import numpy as np
import mujoco
import mujoco.viewer
import onnxruntime as rt

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from mujoco_playground._src import registry

# ── CLI ───────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("policy", nargs="?", default=os.path.join(ROOT, "eros_policy4.onnx"))
parser.add_argument("env",    nargs="?", default="ErosJoystickFlatTerrain")
parser.add_argument("--x",   type=float, default=0.0)
parser.add_argument("--y",   type=float, default=-1.0)
parser.add_argument("--yaw", type=float, default=0.0)
parser.add_argument("--rng", type=int,   default=1)
parser.add_argument("--headless", type=float, default=0.0,
                    help="Run N seconds without GUI and print stats.")
args = parser.parse_args()

print(f"Policy : {args.policy}")
print(f"Env    : {args.env}")

# ── Shared command (written by slider thread, read by sim thread) ─────────────
cmd = {"x": args.x, "y": args.y, "yaw": args.yaw}

# ── Slider window (runs in its own thread) ────────────────────────────────────
def run_slider_window():
    root = tk.Tk()
    root.title("Command Control")
    root.geometry("340x200")
    root.resizable(False, False)

    def make_slider(parent, label, from_, to, init, key, row):
        tk.Label(parent, text=label, width=6, anchor="e").grid(row=row, column=0, padx=6, pady=8)
        var = tk.DoubleVar(value=init)
        def on_change(*_):
            cmd[key] = round(var.get(), 2)
        slider = tk.Scale(
            parent, variable=var, from_=from_, to=to,
            resolution=0.05, orient=tk.HORIZONTAL, length=220,
            command=on_change,
        )
        slider.grid(row=row, column=1, padx=6)
        val_label = tk.Label(parent, textvariable=var, width=5)
        val_label.grid(row=row, column=2, padx=4)

    make_slider(root, "X vel",   -2.0,  2.0,  args.x,   "x",   0)
    make_slider(root, "Y vel",   -2.0,  2.0,  args.y,   "y",   1)
    make_slider(root, "Yaw vel", -1.5,  1.5,  args.yaw, "yaw", 2)

    def reset_cmd():
        cmd["x"] = 0.0; cmd["y"] = 0.0; cmd["yaw"] = 0.0

    tk.Button(root, text="Stop (0,0,0)", command=reset_cmd, width=16).grid(
        row=3, column=0, columnspan=3, pady=10)

    root.mainloop()

if not args.headless:
    slider_thread = threading.Thread(target=run_slider_window, daemon=True)
    slider_thread.start()

# ── ONNX ──────────────────────────────────────────────────────────────────────
onnx_session = rt.InferenceSession(args.policy, providers=["CPUExecutionProvider"])

def onnx_policy(obs):
    return onnx_session.run(["continuous_actions"], {"obs": obs[None].astype(np.float32)})[0][0]

# ── Env (model + constants only) ──────────────────────────────────────────────
eval_env = registry.load(args.env)
mj_model = eval_env.mj_model          # opt.timestep already set to sim_dt
mj_data  = mujoco.MjData(mj_model)

ctrl_dt      = eval_env.dt
n_substeps   = eval_env.n_substeps
action_scale = eval_env._config.action_scale
leg_qadr     = np.asarray(eval_env._leg_qpos_adr)
leg_dadr     = np.asarray(eval_env._leg_dof_adr)
default_pose = np.asarray(eval_env._default_pose)
default_ctrl = np.asarray(eval_env._default_ctrl)
n_leg        = default_pose.shape[0]
imu_id       = mj_model.site("imu").id
home_qpos    = np.asarray(eval_env._init_q)

def sensor(name):
    sid = mj_model.sensor(name).id
    adr, dim = mj_model.sensor_adr[sid], mj_model.sensor_dim[sid]
    return mj_data.sensordata[adr:adr + dim]

phase_dt = 2 * np.pi * ctrl_dt * 1.5

def reset():
    global last_act, phase
    mujoco.mj_resetData(mj_model, mj_data)
    mj_data.qpos[:] = home_qpos
    mj_data.ctrl[:] = default_ctrl
    mujoco.mj_forward(mj_model, mj_data)
    last_act = np.zeros(n_leg)
    phase = np.array([0.0, np.pi])

def get_obs(command):
    gyro    = sensor("gyro")
    gravity = mj_data.site_xmat[imu_id].reshape(3, 3).T @ np.array([0.0, 0.0, -1.0])
    return np.concatenate([
        gyro, gravity, command,
        mj_data.qpos[leg_qadr] - default_pose,
        mj_data.qvel[leg_dadr],
        last_act,
        np.cos(phase), np.sin(phase),
    ])

def fallen():
    return sensor("upvector")[-1] < 0.0 or np.isnan(mj_data.qpos).any()

def control_step(command, obs):
    """One policy step; returns the next observation (same order as the env)."""
    global last_act, phase
    action = onnx_policy(obs)
    ctrl = default_ctrl.copy()
    ctrl[:n_leg] = default_pose + action * action_scale
    mj_data.ctrl[:] = ctrl
    mujoco.mj_step(mj_model, mj_data, nstep=n_substeps)
    next_obs = get_obs(command)          # env builds obs before updating info
    last_act = action
    phase = np.fmod(phase + phase_dt + np.pi, 2 * np.pi) - np.pi
    return next_obs

reset()
command = np.array([cmd["x"], cmd["y"], cmd["yaw"]])
obs = get_obs(command)

# ── Headless check ────────────────────────────────────────────────────────────
if args.headless:
    n = int(args.headless / ctrl_dt); falls = 0; t0 = time.perf_counter()
    start_xy = mj_data.qpos[:2].copy()
    for _ in range(n):
        obs = control_step(command, obs)
        if fallen():
            falls += 1; reset(); obs = get_obs(command)
    wall = time.perf_counter() - t0
    print(f"cmd={command.tolist()} sim={args.headless:.0f}s wall={wall:.2f}s "
          f"({args.headless / wall:.0f}x real time) falls={falls} "
          f"base_z={mj_data.qpos[2]:+.3f} moved_xy={np.round(mj_data.qpos[:2] - start_xy, 2)}")
    sys.exit(0)

# ── Sim loop ──────────────────────────────────────────────────────────────────
_ARROW_BODY_CANDIDATES = ["neck_link", "head_lnk", "torso_link", "base_link"]
arrow_body_id = None
for _name in _ARROW_BODY_CANDIDATES:
    try:
        arrow_body_id = mj_model.body(_name).id
        print(f"Arrow body: '{_name}' (id={arrow_body_id})")
        break
    except Exception:
        pass
if arrow_body_id is None:
    arrow_body_id = eval_env._torso_body_id

step_count = 0
episode    = 0
last_print = time.time()

print("\nViewer running. Adjust sliders in the Control window.\n")

with mujoco.viewer.launch_passive(mj_model, mj_data) as viewer:
    viewer.cam.azimuth   = 100
    viewer.cam.elevation = -12
    viewer.cam.distance  = 2.0
    viewer.cam.lookat[:] = np.array(mj_data.xpos[arrow_body_id])

    while viewer.is_running():
        t0 = time.time()

        command = np.array([cmd["x"], cmd["y"], cmd["yaw"]])
        obs[6:9] = command               # command is read live from sliders
        obs = control_step(command, obs)
        step_count += 1

        if fallen():
            episode += 1
            print(f"Episode {episode} ended at step {step_count}, resetting...")
            step_count = 0
            reset()
            obs = get_obs(command)

        viewer.cam.lookat[:] = np.array(mj_data.xpos[arrow_body_id])
        viewer.sync()

        now = time.time()
        if now - last_print >= 1.0:
            gyro    = sensor("gyro")
            linvel  = sensor("local_linvel")
            accel   = sensor("accelerometer")
            gravity = mj_data.site_xmat[imu_id].reshape(3, 3).T @ np.array([0, 0, -1])

            bz = float(mj_data.qpos[2])
            print(f"\nep={episode} step={step_count:4d}  base_z={bz:+.4f}")
            print(f"  CMD    : x={cmd['x']:+.2f}  y={cmd['y']:+.2f}  yaw={cmd['yaw']:+.2f}")
            print(f"  GYRO   : x={gyro[0]:+.3f}  y={gyro[1]:+.3f}  z={gyro[2]:+.3f}  rad/s")
            print(f"  ACCEL  : x={accel[0]:+.3f}  y={accel[1]:+.3f}  z={accel[2]:+.3f}  m/s²")
            print(f"  LINVEL : x={linvel[0]:+.3f}  y={linvel[1]:+.3f}  z={linvel[2]:+.3f}  m/s")
            print(f"  GRAVITY: x={gravity[0]:+.3f}  y={gravity[1]:+.3f}  z={gravity[2]:+.3f}  (IMU frame)")
            last_print = now

        wait = ctrl_dt - (time.time() - t0)
        if wait > 0:
            time.sleep(wait)
