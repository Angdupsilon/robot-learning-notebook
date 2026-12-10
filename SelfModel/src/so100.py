"""SO-100 arm in MuJoCo with an external RGB-D camera (H8: camera-based self-observation).

The learner never sees the MJCF kinematics. It sees the encoder angles of the 5 arm joints and what an
RGB-D camera reports about a small emissive (LED-like) marker on the gripper: the marker is found by colour
in the rendered image and back-projected with the rendered depth. Actuation is MuJoCo position control
(kp=50, force-limited) under gravity, so commanded and measured joint angles differ.
"""
from __future__ import annotations

import mujoco
import numpy as np
import torch

XML = ("/Users/andychen/Documents/robot-learning-notebook/ethz-course-2026/hw2_robot_control_mdps/"
       "so101_gym/assets/so100_pos_ctrl.xml")
NJ = 5                 # arm joints; the jaw is held closed
HZ = 10
SUB = 50               # 2 ms physics steps per 10 Hz control step
MARKER_R = 0.01
MOUNT = (0.0, 0.03, 0.0)   # marker on the back of the gripper (ee_frame +y): seen in ~78% of babbling frames
CV = np.diag([1.0, -1.0, -1.0])      # MuJoCo camera axes -> OpenCV (x right, y down, z forward)


def look_at(eye, tgt) -> np.ndarray:
    f = np.asarray(tgt, float) - np.asarray(eye, float)
    f /= np.linalg.norm(f)
    x = np.cross(f, [0.0, 0.0, 1.0])
    x /= np.linalg.norm(x)
    return np.concatenate([x, np.cross(x, f)])


class SO100:
    def __init__(self, cam_eye=(0.6, -0.6, 0.55), cam_tgt=(0.05, 0.0, 0.12), fovy=60.0, W=640, H=480,
                 tool=MOUNT, depth_noise=0.003, seed=0):
        spec = mujoco.MjSpec.from_file(XML)
        mat = spec.add_material()
        mat.name, mat.rgba, mat.emission = "led", [1, 0, 1, 1], 1.0
        ee = next(b for b in spec.bodies if b.name == "ee_frame")
        for vis in ee.geoms:                       # debug axis glyphs on the gripper frame (one is red)
            vis.rgba = [0, 0, 0, 0]
        for st in ee.sites:
            st.rgba = [0, 0, 0, 0]
        g = ee.add_geom()
        g.name, g.type, g.size, g.pos = "marker", mujoco.mjtGeom.mjGEOM_SPHERE, [MARKER_R, 0, 0], list(tool)
        g.material, g.contype, g.conaffinity = "led", 0, 0
        cam = spec.worldbody.add_camera()
        cam.name, cam.pos, cam.fovy = "rgbd", list(cam_eye), fovy
        cam.alt.type = mujoco.mjtOrientation.mjORIENTATION_XYAXES
        cam.alt.xyaxes = look_at(cam_eye, cam_tgt)
        self.m = spec.compile()
        self.m.vis.map.znear, self.m.vis.map.zfar = 0.02, 10.0
        self.d = mujoco.MjData(self.m)
        self.W, self.H = W, H
        self.f = (H / 2) / np.tan(np.deg2rad(fovy) / 2)
        self.r = mujoco.Renderer(self.m, H, W)
        self.lo = self.m.jnt_range[:NJ, 0].copy()
        self.hi = self.m.jnt_range[:NJ, 1].copy()
        self.rng = np.random.default_rng(seed)
        self.depth_noise = depth_noise
        self.mid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, "marker")
        self.cid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_CAMERA, "rgbd")
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self, q=None):
        mujoco.mj_resetData(self.m, self.d)
        q = np.zeros(NJ) if q is None else np.asarray(q, float)
        self.d.qpos[:NJ] = q
        self.d.ctrl[:NJ] = q
        mujoco.mj_forward(self.m, self.d)

    def step(self, target):
        self.d.ctrl[:NJ] = np.clip(target, self.lo, self.hi)
        mujoco.mj_step(self.m, self.d, nstep=SUB)
        mujoco.mj_forward(self.m, self.d)

    @property
    def q(self) -> np.ndarray:
        return self.d.qpos[:NJ].copy()

    def to_cam(self, p) -> np.ndarray:
        R = self.d.cam_xmat[self.cid].reshape(3, 3)
        return CV @ R.T @ (np.asarray(p) - self.d.cam_xpos[self.cid])

    def marker_true(self) -> np.ndarray:
        """Oracle: marker centre in the camera (OpenCV) frame."""
        return self.to_cam(self.d.geom_xpos[self.mid])

    # ------------------------------------------------------------------ camera
    def observe(self):
        """Find the marker by colour, back-project with depth. Returns centre (cam frame, m) or None."""
        self.r.update_scene(self.d, camera=self.cid)
        rgb = self.r.render()
        self.r.enable_depth_rendering()
        self.r.update_scene(self.d, camera=self.cid)
        dep = self.r.render()
        self.r.disable_depth_rendering()
        mask = (rgb[..., 0] > 150) & (rgb[..., 1] < 80)          # renders ~(255, 0, 64); nothing else is red
        n = int(mask.sum())
        if n < 4:
            return None
        v, u = np.nonzero(mask)
        # median visible-surface depth of a sphere lies 0.707 r in front of its centre
        z = float(np.median(dep[mask] + self.depth_noise * self.rng.standard_normal(n))) + 0.707 * MARKER_R
        if n < 0.8 * np.pi * (MARKER_R * self.f / z) ** 2:       # partly occluded: centroid is biased
            return None
        uc, vc = u.mean() + 0.5, v.mean() + 0.5
        return np.array([(uc - self.W / 2) * z / self.f, (vc - self.H / 2) * z / self.f, z])


def babble(env: SO100, minutes: float, rng: np.random.Generator, q0=None, render=True):
    """OU random walk of joint targets (as arms.babble), executed under physics at 10 Hz.

    Returns measured q (N,5), detected marker (N,3; NaN where not detected), oracle marker (N,3)."""
    N = max(int(minutes * 60 * HZ), 8)
    env.reset(q0)
    cur = env.q.copy()
    v = np.zeros(NJ)
    span = env.hi - env.lo
    Q, D, X = np.zeros((N, NJ)), np.full((N, 3), np.nan), np.zeros((N, 3))
    for t in range(N):
        v = 0.9 * v + 0.1 * rng.normal(0, 1, NJ) * span * 0.25
        cur = cur + v / HZ
        over, under = cur > env.hi, cur < env.lo
        cur = np.where(over, 2 * env.hi - cur, cur)
        cur = np.where(under, 2 * env.lo - cur, cur)
        v = np.where(over | under, -v, v)
        cur = np.clip(cur, env.lo, env.hi)
        env.step(cur)
        Q[t], X[t] = env.q, env.marker_true()
        if render:
            o = env.observe()
            if o is not None:
                D[t] = o
    return Q, D, X


def sample_targets(env: SO100, T: int, rng: np.random.Generator, min_z=0.03):
    """Targets the real arm can reach without touching anything: random q, marker above the floor, no contact."""
    qs, xs = [], []
    while len(qs) < T:
        q = rng.uniform(env.lo, env.hi)
        env.reset(q)
        if env.d.geom_xpos[env.mid][2] > min_z and env.d.ncon == 0:
            qs.append(q)
            xs.append(env.marker_true())
    return np.array(qs), np.array(xs)


def execute(env: SO100, q_cmd, settle_s=1.0, corrections=3) -> np.ndarray:
    """Drive from home to q_cmd under physics; re-command with the encoder error to cancel gravity sag.
    Returns where the marker actually ends up (cam frame)."""
    q_cmd = np.clip(q_cmd, env.lo, env.hi)
    env.reset()
    cmd = q_cmd.copy()
    for _ in range(corrections + 1):
        for _ in range(int(settle_s * HZ)):
            env.step(cmd)
        cmd = np.clip(cmd + (q_cmd - env.q), env.lo, env.hi)
    return env.marker_true()


def to_t(a) -> torch.Tensor:
    return torch.as_tensor(np.asarray(a), dtype=torch.float32)
