"""Procedurally generated serial arms, babbling data, learned self-models and gradient IK.

Kinematics only. Everything is batched torch on CPU so a full sweep runs on a laptop.
Convention: a body is a set of standard DH parameters plus a tool offset in the last frame.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn

torch.set_default_dtype(torch.float32)


# ---------------------------------------------------------------- bodies
@dataclass
class Arm:
    a: np.ndarray          # (n,) link length along x_i
    alpha: np.ndarray      # (n,) link twist
    d: np.ndarray          # (n,) offset along z_{i-1}
    offset: np.ndarray     # (n,) joint zero offset
    lo: np.ndarray         # (n,) joint lower limit (rad)
    hi: np.ndarray         # (n,) joint upper limit (rad)
    tool: np.ndarray = field(default_factory=lambda: np.zeros(3))  # tool point in last frame
    name: str = "arm"

    @property
    def n(self) -> int:
        return len(self.a)

    @property
    def reach(self) -> float:
        """Upper bound on distance from base to tool point (normaliser for errors)."""
        return float(np.sum(np.hypot(self.a, self.d)) + np.linalg.norm(self.tool))

    def fk(self, q: torch.Tensor) -> torch.Tensor:
        """q: (B, n) -> tool position (B, 3)."""
        B = q.shape[0]
        T = torch.eye(4).expand(B, 4, 4).clone()
        a = torch.as_tensor(self.a, dtype=q.dtype)
        al = torch.as_tensor(self.alpha, dtype=q.dtype)
        d = torch.as_tensor(self.d, dtype=q.dtype)
        off = torch.as_tensor(self.offset, dtype=q.dtype)
        for i in range(self.n):
            th = q[:, i] + off[i]
            ct, st = torch.cos(th), torch.sin(th)
            ca, sa = math.cos(float(al[i])), math.sin(float(al[i]))
            A = torch.zeros(B, 4, 4, dtype=q.dtype)
            A[:, 0, 0], A[:, 0, 1], A[:, 0, 2], A[:, 0, 3] = ct, -st * ca, st * sa, a[i] * ct
            A[:, 1, 0], A[:, 1, 1], A[:, 1, 2], A[:, 1, 3] = st, ct * ca, -ct * sa, a[i] * st
            A[:, 2, 1], A[:, 2, 2], A[:, 2, 3] = sa, ca, d[i]
            A[:, 3, 3] = 1.0
            T = T @ A
        tool = torch.cat([torch.as_tensor(self.tool, dtype=q.dtype), torch.ones(1, dtype=q.dtype)])
        return (T @ tool)[:, :3]

    def sample_q(self, B: int, rng: np.random.Generator) -> torch.Tensor:
        return torch.as_tensor(rng.uniform(self.lo, self.hi, size=(B, self.n)), dtype=torch.float32)


def random_arm(rng: np.random.Generator, n: int | None = None, name: str = "arm") -> Arm:
    """3-7 revolute joints, total reach ~0.4-0.9 m, twists from {0, +-pi/2}."""
    n = int(n or rng.integers(3, 8))
    alpha = rng.choice([0.0, math.pi / 2, -math.pi / 2], size=n)
    alpha[0] = math.pi / 2                       # base yaw joint, then pitch
    lengths = rng.dirichlet(np.ones(n)) * rng.uniform(0.4, 0.9)
    split = rng.uniform(0, 1, size=n)            # how much of each link is along x vs z
    a = lengths * split
    d = lengths * (1 - split)
    d[0] = rng.uniform(0.05, 0.15)               # base height
    offset = rng.uniform(-0.3, 0.3, size=n)
    span = np.deg2rad(rng.uniform(90, 170, size=n))
    lo, hi = -span, span
    tool = np.array([rng.uniform(0.0, 0.08), 0.0, 0.0])
    return Arm(a, alpha, d, offset, lo, hi, tool, name)


# ---------------------------------------------------------------- body changes
def extend_link(arm: Arm, i: int, delta: float) -> Arm:
    new = copy.deepcopy(arm)
    L = math.hypot(new.a[i], new.d[i]) or 1e-6
    new.a[i] += delta * new.a[i] / L
    new.d[i] += delta * new.d[i] / L
    new.name = f"{arm.name}+link{i}{delta:+.2f}"
    return new


def attach_tool(arm: Arm, vec) -> Arm:
    new = copy.deepcopy(arm)
    new.tool = new.tool + np.asarray(vec, dtype=float)
    new.name = f"{arm.name}+tool"
    return new


def lock_joint(arm: Arm, i: int, value: float = 0.0) -> Arm:
    new = copy.deepcopy(arm)
    new.lo[i] = value - 1e-3
    new.hi[i] = value + 1e-3
    new.name = f"{arm.name}+lock{i}"
    return new


# ---------------------------------------------------------------- babbling
HZ = 10  # babbling samples per second (camera rate)


def babble(arm: Arm, minutes: float, rng: np.random.Generator, noise_m: float = 0.002,
           q0: np.ndarray | None = None):
    """Smooth random walk in joint space (OU velocities), reflected at limits.

    Returns q (N, n) and noisy observed tool positions (N, 3)."""
    N = max(int(minutes * 60 * HZ), 8)
    q = np.zeros((N, arm.n))
    cur = q0.copy() if q0 is not None else rng.uniform(arm.lo, arm.hi)
    v = np.zeros(arm.n)
    span = arm.hi - arm.lo
    for t in range(N):
        v = 0.9 * v + 0.1 * rng.normal(0, 1, arm.n) * span * 0.25   # ~ joint-range scaled
        cur = cur + v / HZ
        over, under = cur > arm.hi, cur < arm.lo
        cur = np.where(over, 2 * arm.hi - cur, cur)
        cur = np.where(under, 2 * arm.lo - cur, cur)
        v = np.where(over | under, -v, v)
        cur = np.clip(cur, arm.lo, arm.hi)
        q[t] = cur
    qt = torch.as_tensor(q, dtype=torch.float32)
    with torch.no_grad():
        x = arm.fk(qt)
    x = x + noise_m * torch.randn_like(x)
    return qt, x


# ---------------------------------------------------------------- self-model
def feat(q: torch.Tensor) -> torch.Tensor:
    return torch.cat([torch.sin(q), torch.cos(q)], dim=-1)


class SelfModel(nn.Module):
    """Per-robot forward model: joint angles -> tool position."""

    def __init__(self, n: int, width: int = 256, depth: int = 3):
        super().__init__()
        layers, d_in = [], 2 * n
        for _ in range(depth):
            layers += [nn.Linear(d_in, width), nn.SiLU()]
            d_in = width
        layers.append(nn.Linear(d_in, 3))
        self.net = nn.Sequential(*layers)
        self.register_buffer("mu", torch.zeros(3))
        self.register_buffer("sd", torch.ones(1))

    def forward(self, q):
        return self.net(feat(q)) * self.sd + self.mu


def train_self_model(q, x, steps: int = 3000, lr: float = 2e-3, bs: int = 512, wd: float = 1e-5,
                     model: SelfModel | None = None, seed: int = 0) -> SelfModel:
    torch.manual_seed(seed)
    if model is None:
        model = SelfModel(q.shape[1])
        model.mu = x.mean(0)
        model.sd = x.std(0).mean().reshape(1) + 1e-6
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    N = q.shape[0]
    for _ in range(steps):
        idx = torch.randint(0, N, (min(bs, N),))
        loss = ((model(q[idx]) - x[idx]) ** 2).sum(-1).mean() / model.sd.pow(2).squeeze()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    return model.eval()


# ---------------------------------------------------------------- IK
def nearest_inits(q_mem: torch.Tensor, x_mem: torch.Tensor, targets: torch.Tensor, k: int) -> torch.Tensor:
    """For each target, the k remembered joint configs whose observed tool position is closest. (T,k,n)"""
    d = torch.cdist(targets, x_mem)
    idx = d.topk(k, largest=False).indices
    return q_mem[idx]


def gradient_ik(fk, lo, hi, targets: torch.Tensor, restarts: int = 8, steps: int = 300,
                lr: float = 0.05, seed: int = 0, init_q: torch.Tensor | None = None,
                prefer: torch.Tensor | None = None, tol: float = 0.002) -> torch.Tensor:
    """Solve fk(q) ~= target for each target. fk: (B,n)->(B,3) differentiable.

    q is parameterised through a sigmoid into [lo, hi]. init_q (T, restarts, n) seeds the
    restarts (e.g. from remembered babbling); otherwise uniform random. Returns best q (T, n).
    With `prefer` (T, n), among restarts within `tol` (m) of the best error, return the one closest to
    `prefer` in joint space (keeps a controller on one IK branch)."""
    g = torch.Generator().manual_seed(seed)
    lo_t, hi_t = torch.as_tensor(lo, dtype=torch.float32), torch.as_tensor(hi, dtype=torch.float32)
    T, n = targets.shape[0], len(lo)
    if init_q is not None:
        restarts = init_q.shape[1]
        u = ((init_q.reshape(-1, n) - lo_t) / (hi_t - lo_t)).clamp(1e-3, 1 - 1e-3)
        z = torch.log(u / (1 - u)).detach().clone().requires_grad_(True)
    else:
        z = (torch.rand(T * restarts, n, generator=g) * 4 - 2).requires_grad_(True)
    tgt = targets.repeat_interleave(restarts, 0)
    opt = torch.optim.Adam([z], lr=lr)
    for _ in range(steps):
        q = lo_t + (hi_t - lo_t) * torch.sigmoid(z)
        err = ((fk(q) - tgt) ** 2).sum(-1)
        opt.zero_grad()
        err.sum().backward()
        opt.step()
    with torch.no_grad():
        q = lo_t + (hi_t - lo_t) * torch.sigmoid(z)
        err = ((fk(q) - tgt) ** 2).sum(-1).view(T, restarts)
        if prefer is not None:
            e = err.sqrt()
            ok = e <= e.min(1, keepdim=True).values + tol
            dist = (q.view(T, restarts, n) - prefer[:, None]).abs().sum(-1)
            best = torch.where(ok, dist, torch.full_like(dist, float("inf"))).argmin(1)
        else:
            best = err.argmin(1)
        return q.view(T, restarts, n)[torch.arange(T), best]


def execute(arm: Arm, q: torch.Tensor, targets: torch.Tensor) -> np.ndarray:
    """Send q to the physical arm (clamped to its real limits) and measure tool-to-target error (m)."""
    lo = torch.as_tensor(arm.lo, dtype=torch.float32)
    hi = torch.as_tensor(arm.hi, dtype=torch.float32)
    with torch.no_grad():
        return (arm.fk(q.clamp(lo, hi)) - targets).norm(dim=-1).numpy()


def reach_error(arm: Arm, fk_model, targets: torch.Tensor, lo=None, hi=None, **ik_kw) -> np.ndarray:
    """True tool-to-target distance (m) when solving IK with `fk_model` (and the controller's
    belief about limits lo/hi, default the arm's own) and executing on `arm`."""
    lo = arm.lo if lo is None else lo
    hi = arm.hi if hi is None else hi
    q = gradient_ik(fk_model, lo, hi, targets, **ik_kw)
    return execute(arm, q, targets)


def nn_lookup_error(arm: Arm, q_mem, x_mem, targets) -> np.ndarray:
    """No-model baseline: replay the remembered config whose observed position was closest."""
    q = nearest_inits(q_mem, x_mem, targets, 1)[:, 0]
    return execute(arm, q, targets)


# ---------------------------------------------------------------- structured self-model
def _axis_angle_to_R(w: torch.Tensor) -> torch.Tensor:
    """w: (R,3) -> (R,3,3) via Rodrigues."""
    th = w.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    k = w / th
    K = torch.zeros(w.shape[0], 3, 3, dtype=w.dtype)
    K[:, 0, 1], K[:, 0, 2] = -k[:, 2], k[:, 1]
    K[:, 1, 0], K[:, 1, 2] = k[:, 2], -k[:, 0]
    K[:, 2, 0], K[:, 2, 1] = -k[:, 1], k[:, 0]
    th = th[..., None]
    I = torch.eye(3, dtype=w.dtype).expand_as(K)
    return I + torch.sin(th) * K + (1 - torch.cos(th)) * K @ K


class ChainSelfModel(nn.Module):
    """A serial revolute chain with unknown DH parameters, unknown base pose (camera frame)
    and unknown tool point. Only prior: n revolute joints in series. R parallel restarts."""

    def __init__(self, n: int, R: int = 16, scale: float = 0.5, seed: int = 0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        r = lambda *s: torch.randn(*s, generator=g)
        self.a = nn.Parameter(r(R, n).abs() * scale / n)
        self.d = nn.Parameter(r(R, n) * scale / n)
        self.alpha = nn.Parameter(r(R, n))
        self.off = nn.Parameter(r(R, n) * 0.5)
        self.tool = nn.Parameter(r(R, 3) * 0.02)
        self.w = nn.Parameter(r(R, 3) * 0.5)
        self.t = nn.Parameter(r(R, 3) * 0.05)
        self.best = 0

    def fk_all(self, q: torch.Tensor) -> torch.Tensor:
        """q (N,n) -> (R,N,3)."""
        R, n = self.a.shape
        N = q.shape[0]
        T = torch.eye(4, dtype=q.dtype).expand(R, N, 4, 4).clone()
        Rb = _axis_angle_to_R(self.w)
        T[:, :, :3, :3] = Rb[:, None]
        T[:, :, :3, 3] = self.t[:, None]
        for i in range(n):
            th = q[None, :, i] + self.off[:, i:i + 1]
            ct, st = torch.cos(th), torch.sin(th)
            ca, sa = torch.cos(self.alpha[:, i:i + 1]), torch.sin(self.alpha[:, i:i + 1])
            a, d = self.a[:, i:i + 1], self.d[:, i:i + 1]
            z, o = torch.zeros_like(ct), torch.ones_like(ct)
            A = torch.stack([
                torch.stack([ct, -st * ca, st * sa, a * ct], -1),
                torch.stack([st, ct * ca, -ct * sa, a * st], -1),
                torch.stack([z, sa.expand_as(ct), ca.expand_as(ct), d.expand_as(ct)], -1),
                torch.stack([z, z, z, o], -1)], -2)
            T = T @ A
        tool = torch.cat([self.tool, torch.ones(R, 1, dtype=q.dtype)], -1)
        return (T @ tool[:, None, :, None])[..., :3, 0]

    def forward(self, q):
        return self.fk_all(q)[self.best]


def train_chain_self_model(q, x, R: int = 16, steps: int = 1500, lr: float = 2e-2, bs: int = 1024,
                           seed: int = 0, model: ChainSelfModel | None = None) -> ChainSelfModel:
    torch.manual_seed(seed)
    if model is None:
        model = ChainSelfModel(q.shape[1], R=R, scale=float((x - x.mean(0)).norm(dim=-1).max()) * 1.2,
                               seed=seed)
        with torch.no_grad():
            model.t.copy_(x.mean(0).expand_as(model.t))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    N = q.shape[0]
    for _ in range(steps):
        idx = torch.randint(0, N, (min(bs, N),))
        loss = ((model.fk_all(q[idx]) - x[idx]) ** 2).sum(-1).mean(-1)   # (R,)
        opt.zero_grad()
        loss.sum().backward()
        opt.step()
        sched.step()
    with torch.no_grad():
        full = ((model.fk_all(q) - x) ** 2).sum(-1).mean(-1)
        model.best = int(full.argmin())
        model.train_rmse = float(full.min().sqrt())
    return model.eval()


# ---------------------------------------------------------------- unmodelled effects (H6)
@dataclass
class Imperfect:
    """Wraps an Arm with effects a DH chain cannot express.

    sag: gravity-like deflection (rad) of each joint, varying with the configuration of the chain above it.
    backlash: dead band (rad); the joint lags the motor by backlash/2 opposite to the last motion direction.
    """
    arm: Arm
    sag: float = 0.0
    backlash: float = 0.0

    def __getattr__(self, k):                 # lo, hi, n, reach, sample_q ... come from the arm
        return getattr(self.arm, k)

    def q_eff(self, q: torch.Tensor, direction: torch.Tensor | None = None) -> torch.Tensor:
        cum = torch.cumsum(q, dim=-1)
        lever = torch.as_tensor(np.cumsum(np.hypot(self.arm.a, self.arm.d)[::-1])[::-1].copy(),
                                dtype=q.dtype) / self.arm.reach
        qe = q + self.sag * torch.cos(cum) * lever
        if direction is not None and self.backlash > 0:
            qe = qe - 0.5 * self.backlash * direction
        return qe

    def fk(self, q: torch.Tensor, direction: torch.Tensor | None = None) -> torch.Tensor:
        return self.arm.fk(self.q_eff(q, direction))


def babble_imperfect(body: Imperfect, minutes: float, rng: np.random.Generator, noise_m: float = 0.002):
    """Same random walk as `babble`, but observations go through the unmodelled effects."""
    q, _ = babble(body.arm, minutes, rng, noise_m=0.0)
    dq = torch.diff(q, dim=0, prepend=q[:1])
    direction = torch.sign(dq)
    with torch.no_grad():
        x = body.fk(q, direction)
    return q, x + noise_m * torch.randn_like(x)


def execute_imperfect(body: Imperfect, q: torch.Tensor, targets: torch.Tensor, seed: int = 0) -> np.ndarray:
    """Execute with an unknown approach direction per joint (random sign)."""
    lo = torch.as_tensor(body.lo, dtype=torch.float32)
    hi = torch.as_tensor(body.hi, dtype=torch.float32)
    g = torch.Generator().manual_seed(seed)
    direction = torch.randint(0, 2, q.shape, generator=g).float() * 2 - 1
    with torch.no_grad():
        return (body.fk(q.clamp(lo, hi), direction) - targets).norm(dim=-1).numpy()


class ResidualSelfModel(nn.Module):
    """Learned chain (global structure) + small MLP residual (unmodelled smooth effects)."""

    def __init__(self, chain: ChainSelfModel, n: int, width: int = 128):
        super().__init__()
        self.chain = chain
        self.res = nn.Sequential(nn.Linear(2 * n, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
                                 nn.Linear(width, 3))
        nn.init.zeros_(self.res[-1].weight)
        nn.init.zeros_(self.res[-1].bias)

    def forward(self, q):
        return self.chain(q) + self.res(feat(q))


def train_residual(chain: ChainSelfModel, q, x, steps: int = 1500, lr: float = 1e-3, wd: float = 1e-3,
                   seed: int = 0) -> ResidualSelfModel:
    """Freeze the chain, fit the residual to what the chain leaves unexplained."""
    torch.manual_seed(seed)
    for p in chain.parameters():
        p.requires_grad_(False)
    m = ResidualSelfModel(chain, q.shape[1])
    opt = torch.optim.AdamW(m.res.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    N = q.shape[0]
    for _ in range(steps):
        idx = torch.randint(0, N, (min(512, N),))
        loss = ((m(q[idx]) - x[idx]) ** 2).sum(-1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    return m.eval()
