"""
Inspect the EROS striker setup: head/neck, camera, field of view, ball, goal.

Usage:
    python view_striker.py

Kinematic only (no physics): the robot stands in its home pose and you move
things with the sliders in the "Striker inspector" window:
  * Neck (pan) / Head (tilt): within head_config ranges of striker.py
  * Robot yaw: turn the whole robot
  * Ball forward / left: ball position relative to the torso, in the robot's
    heading frame (the same frame the policy sees)

The 3D viewer draws the camera field of view (yellow rays, out to the ground or
2 m), the robot forward direction (blue) and the line to the goal (white).
The inspector window shows the head camera image and the numbers the policy
would get: ball/goal in the heading frame and whether the ball is in view.
"""
import os
import sys
import tkinter as tk

# The head-camera image is rendered offscreen with EGL so it doesn't share
# GLFW/OpenGL state with the 3D viewer window (that froze the viewer).
os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import mujoco.viewer
import numpy as np
from PIL import Image, ImageTk

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from mujoco_playground._src import registry  # noqa: E402

env = registry.load("ErosStrikerKick")
cfg = env._config
hc, cc = cfg.head_config, cfg.camera_config
m = env.mj_model
d = mujoco.MjData(m)

home = np.asarray(env._init_q).copy()
neck_q, head_q = env._head_qadr
bq = env._ball_qadr
imu_id, torso_id, cam_site = env._imu_site_id, env._torso_body_id, env._cam_site
cam_axes = np.asarray(env._cam_axes)  # rows: forward, left, up (site frame)
fwd_axis = np.asarray(env._fwd_axis)
goal_xy = np.asarray(env._goal_xy)
br = env._ball_radius
base_quat0 = home[3:7].copy()

renderer = mujoco.Renderer(m, height=240, width=320)


def heading():
    f = (d.xmat[torso_id].reshape(3, 3) @ fwd_axis)[:2]
    f /= np.linalg.norm(f)
    return f, np.array([-f[1], f[0]])


def update_pose(neck, tilt, yaw, ball_fwd, ball_left):
    d.qpos[:] = home
    q = np.zeros(4)
    mujoco.mju_axisAngle2Quat(q, np.array([0.0, 0.0, 1.0]), yaw)
    mujoco.mju_mulQuat(d.qpos[3:7], base_quat0, q)
    d.qpos[neck_q], d.qpos[head_q] = neck, tilt
    d.qvel[:] = 0
    mujoco.mj_forward(m, d)
    f, l = heading()
    xy = d.site_xpos[imu_id][:2] + ball_fwd * f + ball_left * l
    d.qpos[bq:bq + 3] = [xy[0], xy[1], br]
    d.qpos[bq + 3:bq + 7] = [1, 0, 0, 0]
    mujoco.mj_forward(m, d)


def camera_frame():
    R = d.site_xmat[cam_site].reshape(3, 3)
    return d.site_xpos[cam_site].copy(), R @ cam_axes[0], R @ cam_axes[1], R @ cam_axes[2]


def ball_in_view():
    pos, fw, le, up = camera_frame()
    rel = d.qpos[bq:bq + 3] - pos
    f, l, u = rel @ fw, rel @ le, rel @ up
    ok = (f > 0.05 and abs(np.arctan2(l, f)) < cc.half_hfov
          and abs(np.arctan2(u, f)) < cc.half_vfov and np.linalg.norm(rel) < cc.max_range)
    return ok, np.degrees(np.arctan2(l, f)), np.degrees(np.arctan2(u, f))


def add_line(scn, a, b, rgba, width=0.004):
    if scn.ngeom >= scn.maxgeom:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.zeros(9), np.asarray(rgba, float))
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, width, a, b)
    scn.ngeom += 1


def draw_overlays(scn):
    scn.ngeom = 0
    pos, fw, le, up = camera_frame()
    th, tv = np.tan(cc.half_hfov), np.tan(cc.half_vfov)
    for sh, sv in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
        ray = fw + sh * th * le + sv * tv * up
        ray /= np.linalg.norm(ray)
        t = 2.0 if ray[2] >= -1e-6 else min(2.0, -pos[2] / ray[2])  # stop at the ground
        add_line(scn, pos, pos + t * ray, (1, 0.9, 0, 1), 0.003)
    add_line(scn, pos, pos + 0.3 * fw, (1, 0.5, 0, 1), 0.005)  # camera axis
    f, _ = heading()
    t0 = np.array([*d.site_xpos[imu_id][:2], 0.02])
    add_line(scn, t0, t0 + 0.4 * np.array([f[0], f[1], 0]), (0.1, 0.4, 1, 1), 0.008)
    add_line(scn, t0, np.array([goal_xy[0], goal_xy[1], 0.02]), (1, 1, 1, 0.6), 0.003)


# ── UI ────────────────────────────────────────────────────────────────────────
root = tk.Tk()
root.title("Striker inspector")
vars_ = {}


def slider(row, label, lo, hi, init, res):
    tk.Label(root, text=label, anchor="e", width=16).grid(row=row, column=0, padx=4)
    v = tk.DoubleVar(value=init)
    tk.Scale(root, variable=v, from_=lo, to=hi, resolution=res, orient=tk.HORIZONTAL, length=260).grid(row=row, column=1)
    vars_[label] = v


slider(0, "Neck pan (rad)", hc.neck_range[0], hc.neck_range[1], 0.0, 0.01)
slider(1, "Head tilt (rad)", hc.head_range[0], hc.head_range[1], hc.default_tilt, 0.01)
# EROS faces world -y at yaw 0; +pi/2 turns it to face the opponent goal (+x).
slider(2, "Robot yaw (rad)", -3.14, 3.14, 1.57, 0.01)
slider(3, "Ball forward (m)", -1.0, 3.0, 0.6, 0.01)
slider(4, "Ball left (m)", -1.5, 1.5, 0.0, 0.01)
info = tk.Label(root, justify="left", font=("Courier", 10), anchor="w")
info.grid(row=5, column=0, columnspan=2, sticky="w", padx=6)
img_label = tk.Label(root)
img_label.grid(row=0, column=2, rowspan=6, padx=6, pady=6)
tk.Label(root, text="head_cam (robot view)").grid(row=6, column=2)

update_pose(0.0, hc.default_tilt, 1.57, 0.6, 0.0)
viewer = mujoco.viewer.launch_passive(m, d)
viewer.cam.distance, viewer.cam.elevation = 2.0, -20
with viewer.lock():
    viewer.opt.frame = mujoco.mjtFrame.mjFRAME_SITE  # show site frames (IMU, feet, camera)


def shutdown():
    viewer.close()
    renderer.close()
    root.destroy()


def tick():
    if not viewer.is_running():
        shutdown()
        return
    v = {k: var.get() for k, var in vars_.items()}
    with viewer.lock():
        update_pose(v["Neck pan (rad)"], v["Head tilt (rad)"], v["Robot yaw (rad)"],
                    v["Ball forward (m)"], v["Ball left (m)"])
        draw_overlays(viewer.user_scn)
        viewer.cam.lookat[:] = d.site_xpos[imu_id]
    viewer.sync()

    renderer.update_scene(d, camera="head_cam")
    img = Image.fromarray(renderer.render())
    photo = ImageTk.PhotoImage(img)
    img_label.configure(image=photo)
    img_label.image = photo

    ok, az, el = ball_in_view()
    f, l = heading()
    rel_b = d.qpos[bq:bq + 2] - d.site_xpos[imu_id][:2]
    rel_g = goal_xy - d.site_xpos[imu_id][:2]
    cam = d.site_xpos[cam_site]
    info.configure(text=(
        f"ball in view : {'YES' if ok else 'no'}   (azimuth {az:+.0f} deg, elevation {el:+.0f} deg;\n"
        f"               FOV +-{np.degrees(cc.half_hfov):.0f} x +-{np.degrees(cc.half_vfov):.0f} deg)\n"
        f"ball (policy): fwd {rel_b @ f:+.2f} m  left {rel_b @ l:+.2f} m\n"
        f"goal (policy): fwd {rel_g @ f:+.2f} m  left {rel_g @ l:+.2f} m\n"
        f"camera height: {cam[2]:.3f} m   IMU height: {d.site_xpos[imu_id][2]:.3f} m"))
    root.after(50, tick)


root.protocol("WM_DELETE_WINDOW", shutdown)
root.after(50, tick)
root.mainloop()
