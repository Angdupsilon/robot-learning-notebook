"""H7: tool keypoints, pose self-model, latent-action effect encoder, per-robot latent decoder, pose servo.

Observation of the tool = 3 keypoints: tool point p0, p0 + 3 cm along tool x, p0 + 3 cm along tool y.
The effect encoder sees only keypoints (relative to p0) and their displacement: never joints, never absolute
position, so it is body-agnostic by construction.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

from arms import Arm, ChainSelfModel, babble, feat

KP_OFF = torch.tensor([[0.0, 0.0, 0.0], [0.03, 0.0, 0.0], [0.0, 0.03, 0.0]])
NOISE = 0.002
STEP = 0.01  # max commanded displacement per keypoint per control step (m), matches babbling speed


# ---------------------------------------------------------------- true keypoints
def _dh_T(a, alpha, d, off, q):
    """Batched DH chain. a/alpha/d/off: (R,n) tensors, q (N,n) -> (R,N,4,4)."""
    R, n = a.shape
    N = q.shape[0]
    T = torch.eye(4, dtype=q.dtype).expand(R, N, 4, 4).clone()
    for i in range(n):
        th = q[None, :, i] + off[:, i:i + 1]
        ct, st = torch.cos(th), torch.sin(th)
        ca, sa = torch.cos(alpha[:, i:i + 1]), torch.sin(alpha[:, i:i + 1])
        ai, di = a[:, i:i + 1], d[:, i:i + 1]
        z, o = torch.zeros_like(ct), torch.ones_like(ct)
        A = torch.stack([
            torch.stack([ct, -st * ca, st * sa, ai * ct], -1),
            torch.stack([st, ct * ca, -ct * sa, ai * st], -1),
            torch.stack([z, sa.expand_as(ct), ca.expand_as(ct), di.expand_as(ct)], -1),
            torch.stack([z, z, z, o], -1)], -2)
        T = T @ A
    return T


def true_kp(arm: Arm, q: torch.Tensor) -> torch.Tensor:
    """(N,n) -> keypoints (N,3,3) in the world (camera) frame."""
    t = lambda v: torch.as_tensor(v, dtype=q.dtype)[None]
    T = _dh_T(t(arm.a), t(arm.alpha), t(arm.d), t(arm.offset), q)[0]          # (N,4,4)
    pts = torch.as_tensor(arm.tool, dtype=q.dtype)[None] + KP_OFF               # (3,3) in last frame
    ph = torch.cat([pts, torch.ones(3, 1)], -1)                                  # (3,4)
    return (T[:, None] @ ph[None, :, :, None])[..., :3, 0]                       # (N,3,3)


def babble_kp(arm: Arm, minutes: float, rng: np.random.Generator, noise_m: float = NOISE):
    q, _ = babble(arm, minutes, rng, noise_m=0.0)
    with torch.no_grad():
        kp = true_kp(arm, q)
    return q, kp + noise_m * torch.randn_like(kp)


def set_kp_len(L: float):
    """Distance of the two orientation keypoints from the tool point (3 cm default; ~10 cm = a gripper)."""
    global KP_OFF
    KP_OFF = torch.tensor([[0.0, 0.0, 0.0], [L, 0.0, 0.0], [0.0, L, 0.0]])


def kp_len() -> float:
    return float(KP_OFF[1, 0])


def rel(kp):            # orientation part the encoder may see: (p1 - p0, p2 - p0) / keypoint length -> (N,6)
    return (kp[:, 1:] - kp[:, :1]).reshape(-1, 6) / kp_len()


# ---------------------------------------------------------------- learned pose chain (explicit control)
class PoseChain(ChainSelfModel):
    """Learned chain whose tool carries 3 keypoints (learned in the last frame)."""

    def __init__(self, n, R=16, scale=0.5, seed=0):
        super().__init__(n, R, scale, seed)
        g = torch.Generator().manual_seed(seed + 7)
        self.kp_tool = nn.Parameter(torch.randn(R, 3, 3, generator=g) * 0.02)

    def kp_all(self, q):
        from arms import _axis_angle_to_R
        T = _dh_T(self.a, self.alpha, self.d, self.off, q)                       # (R,N,4,4)
        B = torch.eye(4, dtype=q.dtype).expand(self.a.shape[0], 4, 4).clone()
        B[:, :3, :3] = _axis_angle_to_R(self.w)
        B[:, :3, 3] = self.t
        T = B[:, None] @ T
        ph = torch.cat([self.kp_tool, torch.ones(self.kp_tool.shape[0], 3, 1)], -1)  # (R,3,4)
        return (T[:, :, None] @ ph[:, None, :, :, None])[..., :3, 0]             # (R,N,3,3)

    def forward(self, q):
        return self.kp_all(q)[self.best]


def train_pose_chain(q, kp, R=32, steps=1500, lr=2e-2, bs=1024, seed=0):
    torch.manual_seed(seed)
    x = kp[:, 0]
    m = PoseChain(q.shape[1], R=R, scale=float((x - x.mean(0)).norm(dim=-1).max()) * 1.2, seed=seed)
    with torch.no_grad():
        m.t.copy_(x.mean(0).expand_as(m.t))
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    N = q.shape[0]
    for _ in range(steps):
        idx = torch.randint(0, N, (min(bs, N),))
        loss = ((m.kp_all(q[idx]) - kp[idx]) ** 2).sum(-1).mean((-1, -2))
        opt.zero_grad()
        loss.sum().backward()
        opt.step()
        sched.step()
    with torch.no_grad():
        full = ((m.kp_all(q) - kp) ** 2).sum(-1).mean((-1, -2))
        m.best = int(full.argmin())
    return m.eval()


# ---------------------------------------------------------------- latent action model (shared)
def mlp(i, o, w=256, depth=3):
    layers, d = [], i
    for _ in range(depth):
        layers += [nn.Linear(d, w), nn.SiLU()]
        d = w
    return nn.Sequential(*layers, nn.Linear(d, o))


class EffectLAM(nn.Module):
    """E(rel_t, d) -> z ;  D(rel_t, z) -> d.  d = keypoint displacement (9), rel_t = orientation (6)."""

    def __init__(self, zdim=6, d_scale=0.01):
        super().__init__()
        self.E, self.D, self.d_scale = mlp(15, zdim), mlp(6 + zdim, 9), d_scale

    def encode(self, kp_t, d):
        return self.E(torch.cat([rel(kp_t), d.reshape(-1, 9) / self.d_scale], -1))

    def decode(self, kp_t, z):
        return self.D(torch.cat([rel(kp_t), z], -1)).reshape(-1, 3, 3) * self.d_scale


def train_lam(kp_t, kp_n, steps=6000, bs=2048, zdim=6, z_noise=0.05, seed=0):
    torch.manual_seed(seed)
    lam = EffectLAM(zdim)
    opt = torch.optim.AdamW(lam.parameters(), lr=1e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    d = kp_n - kp_t
    N = kp_t.shape[0]
    for _ in range(steps):
        idx = torch.randint(0, N, (bs,))
        z = lam.encode(kp_t[idx], d[idx])
        zn = z + z_noise * torch.randn_like(z)
        loss = ((lam.decode(kp_t[idx], zn) - d[idx]) ** 2).sum((-1, -2)).mean() / lam.d_scale ** 2 \
            + 1e-3 * (z ** 2).sum(-1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    return lam.eval()


# ---------------------------------------------------------------- per-robot latent decoder
class LatentDecoder(nn.Module):
    """G(q, z) -> dq, learned from the robot's own babbling via hindsight z = E(o_t, o_t+1)."""

    def __init__(self, n, zdim=6):
        super().__init__()
        self.net = mlp(2 * n + zdim, n)
        self.register_buffer("s", torch.ones(n))

    def forward(self, q, z):
        return self.net(torch.cat([feat(q), z], -1)) * self.s


def train_decoder(lam, q, kp, steps=3000, bs=512, seed=0):
    torch.manual_seed(seed)
    with torch.no_grad():
        z = lam.encode(kp[:-1], kp[1:] - kp[:-1])
    dq = q[1:] - q[:-1]
    G = LatentDecoder(q.shape[1], z.shape[1])
    G.s = dq.std(0) + 1e-6
    opt = torch.optim.AdamW(G.parameters(), lr=1e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    N = dq.shape[0]
    for _ in range(steps):
        idx = torch.randint(0, N, (min(bs, N),))
        loss = (((G(q[idx], z[idx]) - dq[idx]) / G.s) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    return G.eval()


# ---------------------------------------------------------------- control
def jac(fn, q, out_dim):
    q = q.detach().requires_grad_(True)
    y = fn(q).reshape(q.shape[0], -1)
    rows = [torch.autograd.grad(y[:, k].sum(), q, retain_graph=k < out_dim - 1)[0] for k in range(out_dim)]
    return torch.stack(rows, 1)


def dls(J, dx, lam=0.02):
    m = J.shape[1]
    JJt = J @ J.transpose(1, 2) + lam ** 2 * torch.eye(m)
    return (J.transpose(1, 2) @ torch.linalg.solve(JJt, dx[..., None]))[..., 0]


def desired(kp, kp_tgt, task):
    """Desired keypoint displacement this step. reach: pure translation of the tool (orientation held)."""
    if task == "reach":
        d = (kp_tgt[:, :1] - kp[:, :1]).expand(-1, 3, -1)
    else:
        d = kp_tgt - kp
    n = d.norm(dim=-1).max(-1).values.clamp_min(STEP)[:, None, None]
    return d * (STEP / n)


def make_actor(kind, model=None, lam=None, G=None, max_dq=0.15):
    def act(q, kp, kp_tgt, task):
        d = desired(kp, kp_tgt, task)
        if kind == "xyz_chain":
            J = jac(model, q, 3)
            dq = dls(J, d[:, 0])
        elif kind in ("pose_chain", "true_pose"):
            if task == "reach":                       # position rows only: orientation is free
                J = jac(lambda qq: model(qq)[:, 0], q, 3)
                dq = dls(J, d[:, 0])
            else:
                J = jac(model, q, 9)
                dq = dls(J, d.reshape(-1, 9))
        elif kind == "latent":
            with torch.no_grad():
                dq = G(q, lam.encode(kp, d))
        elif kind == "latent_sm":
            # EXPLORATORY: z -> shared forward decoder -> predicted keypoint effect -> structured self-model DLS
            with torch.no_grad():
                d_hat = lam.decode(kp, lam.encode(kp, d))
            J = jac(model, q, 9)
            dq = dls(J, d_hat.reshape(-1, 9))
        return dq.clamp(-max_dq, max_dq)
    return act


def angle_deg(kp, kp_tgt):
    u = kp[:, 1] - kp[:, 0]
    v = kp_tgt[:, 1] - kp_tgt[:, 0]
    c = (u * v).sum(-1) / (u.norm(dim=-1) * v.norm(dim=-1)).clamp_min(1e-9)
    return torch.rad2deg(torch.arccos(c.clamp(-1, 1)))


def servo(arm: Arm, act, q0, kp_tgt, task, T=120, seed=0):
    g = torch.Generator().manual_seed(seed)
    lo = torch.as_tensor(arm.lo, dtype=torch.float32)
    hi = torch.as_tensor(arm.hi, dtype=torch.float32)
    q = q0.clone()
    for _ in range(T):
        with torch.no_grad():
            kp = true_kp(arm, q)
        kp_obs = kp + NOISE * torch.randn(kp.shape, generator=g)
        q = torch.minimum(torch.maximum(q + act(q, kp_obs, kp_tgt, task), lo), hi)
    with torch.no_grad():
        kp = true_kp(arm, q)
    pos = (kp[:, 0] - kp_tgt[:, 0]).norm(dim=-1)
    ang = angle_deg(kp, kp_tgt)
    ok = pos < 0.01 if task == "reach" else (pos < 0.01) & (ang < 15)
    return ok.numpy(), pos.numpy(), ang.numpy()


def local_targets(arm: Arm, E: int, rng: np.random.Generator, spread=0.5):
    q0 = arm.sample_q(E, rng)
    lo = torch.as_tensor(arm.lo, dtype=torch.float32)
    hi = torch.as_tensor(arm.hi, dtype=torch.float32)
    qt = torch.minimum(torch.maximum(q0 + torch.as_tensor(rng.uniform(-spread, spread, q0.shape),
                                                             dtype=torch.float32), lo), hi)
    with torch.no_grad():
        return q0, true_kp(arm, qt)
