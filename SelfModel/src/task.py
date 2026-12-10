"""Kinematic pick-and-place through a self-model interface (H4).

The shared policy only ever sees task space: tool position, object, goal, gripper state. It outputs a tool
*waypoint* (a scene point: the object or goal, optionally HOVER above it) and a gripper command. The interface
(`WaypointInterface`, built on a self-model) turns the waypoint into joint commands: Cartesian sub-targets at most
2 cm apart, IK through the self-model (seeded from remembered poses, branch-consistent, with a committed global
plan when the straight line is blocked), and a per-step joint-change clamp. The world is kinematic: closing the
gripper within GRASP_R of the object attaches it to the true tool point; opening releases it.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from arms import Arm, gradient_ik, reach_error

STEP = 0.02       # unused: left from the earlier displacement-output policy (interface uses cart_step)
GRASP_R = 0.012   # grasp radius (m)
SUCCESS_R = 0.015 # object-to-goal distance for success (m)
HOVER = 0.05      # approach height (m)
OBS_NOISE = 0.002


# ---------------------------------------------------------------- expert (task space only)
def expert(ee, obj, goal, holding):
    """Markov scripted expert. ee/obj/goal (B,3), holding (B,) bool -> waypoint (B,3), close (B,) bool.

    The waypoint is the intent: where the tool should go next (hover above, or at, the object / goal)."""
    up = torch.tensor([0.0, 0.0, HOVER])
    tgt_obj = torch.where(((ee - obj)[:, :2].norm(dim=-1) > 0.01)[:, None], obj + up, obj)
    tgt_goal = torch.where(((ee - goal)[:, :2].norm(dim=-1) > 0.01)[:, None], goal + up, goal)
    tgt = torch.where(holding[:, None], tgt_goal, tgt_obj)
    close = torch.where(holding, (ee - goal).norm(dim=-1) > 0.008, (ee - obj).norm(dim=-1) < 0.008)
    return tgt, close


def policy_input(ee, obj, goal, holding):
    do, dg = obj - ee, goal - ee
    dist = torch.stack([do.norm(dim=-1), do[:, :2].norm(dim=-1), dg.norm(dim=-1), dg[:, :2].norm(dim=-1)], -1)
    return torch.cat([ee, do / 0.1, dg / 0.1, dist / 0.01, holding.float()[:, None]], -1)


class TaskPolicy(nn.Module):
    """The frozen shared policy: task-space state -> (waypoint, close). Never sees a body.

    Intent is structured: the waypoint is the seen object (or goal, when holding), either at it or HOVER above
    it. The network outputs two logits: hover-vs-at and close-vs-open."""

    def __init__(self, width=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(14, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
                                 nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 2))

    def logits(self, ee, obj, goal, holding):
        return self.net(policy_input(ee, obj, goal, holding))

    def forward(self, ee, obj, goal, holding):
        out = self.logits(ee, obj, goal, holding)
        anchor = torch.where(holding[:, None], goal, obj)
        hover = (out[:, 0] > 0).float()[:, None]
        return anchor + hover * torch.tensor([0.0, 0.0, HOVER]), out[:, 1] > 0


def _task_batch(B, g):
    box_lo, box = torch.tensor([-0.8, -0.8, -0.2]), torch.tensor([1.6, 1.6, 0.9])
    obj = torch.rand(B, 3, generator=g) * box + box_lo
    goal = torch.rand(B, 3, generator=g) * box + box_lo
    holding = torch.rand(B, generator=g) < 0.5
    anchor = torch.where(holding[:, None], goal, obj)
    u = torch.rand(B, 1, generator=g)
    scale = torch.where(u < 0.3, 0.004, torch.where(u < 0.6, 0.015, torch.where(u < 0.8, 0.05, 0.4)))
    ee = anchor + torch.randn(B, 3, generator=g) * scale
    ee[:, 2] += torch.where(torch.rand(B, generator=g) < 0.3, HOVER, 0.0)
    obj_in = torch.where(holding[:, None], ee, obj)    # a held object moves with the tool
    return ee, obj_in, goal, holding


def train_task_policy(steps=6000, B=4096, seed=0):
    """Behaviour cloning on task-space states (no robot involved: a free-floating tool)."""
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    pol = TaskPolicy()
    opt = torch.optim.AdamW(pol.parameters(), lr=1e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        ee, obj, goal, holding = _task_batch(B, g)
        tgt_t, close_t = expert(ee, obj, goal, holding)
        hover_t = ((tgt_t - torch.where(holding[:, None], goal, obj)).norm(dim=-1) > 1e-6).float()
        out = pol.logits(ee, obj, goal, holding)
        loss = nn.functional.binary_cross_entropy_with_logits(out[:, 0], hover_t) \
            + nn.functional.binary_cross_entropy_with_logits(out[:, 1], close_t.float())
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    return pol.eval()


# ---------------------------------------------------------------- interface
def jacobian(fk, q):
    q = q.detach().requires_grad_(True)
    x = fk(q)
    rows = [torch.autograd.grad(x[:, k].sum(), q, retain_graph=k < 2)[0] for k in range(3)]
    return x.detach(), torch.stack(rows, 1)           # (B,3), (B,3,n)


def dls(J, dx, lam=0.02):
    JJt = J @ J.transpose(1, 2) + lam ** 2 * torch.eye(3)
    return (J.transpose(1, 2) @ torch.linalg.solve(JJt, dx[..., None]))[..., 0]


# ---------------------------------------------------------------- rollout
def sample_tasks(body: Arm, E: int, rng: np.random.Generator):
    """Object and goal at reachable tool positions; start from a random configuration."""
    with torch.no_grad():
        obj = body.fk(body.sample_q(E, rng))
        goal = body.fk(body.sample_q(E, rng))
    q0 = body.sample_q(E, rng)
    return q0, obj, goal


def rollout(body: Arm, act_fn, q0, obj, goal, ee_obs: str = "vision", self_model=None,
            lo=None, hi=None, T: int = 150, seed: int = 0):
    """act_fn(q, ee_seen, obj_seen, goal, holding) -> (dq, close). Returns success (E,) and final error (E,).

    ee_obs='vision': the policy sees the true tool position + noise (camera).
    ee_obs='proprio': it sees self_model(q) (no camera on the tool).
    The object position is seen by camera in both modes; when held, it is seen where it really is."""
    g = torch.Generator().manual_seed(seed)
    lo = torch.as_tensor(body.lo if lo is None else lo, dtype=torch.float32)
    hi = torch.as_tensor(body.hi if hi is None else hi, dtype=torch.float32)
    blo, bhi = torch.as_tensor(body.lo, dtype=torch.float32), torch.as_tensor(body.hi, dtype=torch.float32)
    q = q0.clone()
    obj = obj.clone()
    E = q.shape[0]
    holding = torch.zeros(E, dtype=torch.bool)
    released = torch.zeros(E, dtype=torch.bool)
    for _ in range(T):
        with torch.no_grad():
            ee_true = body.fk(q)
        if ee_obs == "vision":
            ee_seen = ee_true + OBS_NOISE * torch.randn(E, 3, generator=g)
        else:
            with torch.no_grad():
                ee_seen = self_model(q)
        obj_seen = obj + OBS_NOISE * torch.randn(E, 3, generator=g)
        dq, close = act_fn(q, ee_seen, obj_seen, goal, holding)
        active = ~released
        q = torch.where(active[:, None], torch.minimum(torch.maximum(q + dq, torch.maximum(lo, blo)),
                                                       torch.minimum(hi, bhi)), q)
        with torch.no_grad():
            ee_true = body.fk(q)
        grab = active & ~holding & close & ((ee_true - obj).norm(dim=-1) < GRASP_R)
        drop = active & holding & ~close
        holding = (holding | grab) & ~drop
        released = released | drop
        obj = torch.where(holding[:, None], ee_true, obj)
    err = (obj - goal).norm(dim=-1)
    return (released & (err < SUCCESS_R)).numpy(), err.numpy()


class WaypointInterface:
    """Shared policy (waypoint intent) + self-model -> joint commands.

    Every `every` steps, or when the waypoint jumps, solve IK for the waypoint on the self-model, seeded from
    the current q, the last solution and the k remembered configs nearest the waypoint. Then move toward the
    solution in joint space by at most max_dq per joint per step. With bias_correct, the IK target is shifted
    by (model prediction - camera observation) of the tool, which cancels a constant model offset."""

    def __init__(self, policy, fk_model, lo, hi, q_mem=None, x_mem=None, k=6, every=5, iters=60,
                 max_dq=0.15, bias_correct=False, n_rand=6, seed=0):
        self.policy, self.fk, self.k, self.every, self.iters = policy, fk_model, k, every, iters
        self.lo = torch.as_tensor(lo, dtype=torch.float32)
        self.hi = torch.as_tensor(hi, dtype=torch.float32)
        self.q_mem, self.x_mem, self.max_dq, self.bias = q_mem, x_mem, max_dq, bias_correct
        self.t, self.q_star, self.last_tgt = 0, None, None
        self.n_rand, self.g = n_rand, torch.Generator().manual_seed(seed)
        self.esc_tol, self.esc_restarts, self.esc_iters = 0.005, 32, 300
        self.cart_step = 0.02
        self.plan = self.plan_tgt = self.plan_on = None

    def _solve(self, q, tgt, iters):
        inits = [q[:, None], self.q_star[:, None]] if self.q_star is not None else [q[:, None]]
        if self.q_mem is not None:
            idx = torch.cdist(tgt, self.x_mem).topk(self.k, largest=False).indices
            inits.append(self.q_mem[idx])
        if self.n_rand:
            u = torch.rand(q.shape[0], self.n_rand, q.shape[1], generator=self.g)
            inits.append(self.lo + (self.hi - self.lo) * u)
        init = torch.cat(inits, 1).clamp(self.lo + 1e-3, self.hi - 1e-3)
        sol = gradient_ik(self.fk, self.lo, self.hi, tgt, init_q=init, steps=iters, lr=0.05, prefer=q)
        # escalate: where the self-model says the solution still misses by > esc_tol, retry with many restarts
        with torch.no_grad():
            miss = (self.fk(sol) - tgt).norm(dim=-1) > self.esc_tol
        if miss.any():
            m = miss.nonzero().flatten()
            u = torch.rand(len(m), self.esc_restarts, q.shape[1], generator=self.g)
            init2 = torch.cat([sol[m, None], self.lo + (self.hi - self.lo) * u], 1).clamp(self.lo + 1e-3,
                                                                                         self.hi - 1e-3)
            sol2 = gradient_ik(self.fk, self.lo, self.hi, tgt[m], init_q=init2, steps=self.esc_iters, lr=0.05,
                               prefer=q[m])
            sol = sol.clone()
            sol[m] = sol2
        return sol

    def __call__(self, q, ee_seen, obj_seen, goal, holding):
        with torch.no_grad():
            tgt, close = self.policy(ee_seen, torch.where(holding[:, None], ee_seen, obj_seen), goal, holding)
            x_now = self.fk(q)
            if self.bias:
                tgt = tgt - (ee_seen - x_now)
            # Cartesian interpolation: next sub-target at most cart_step along the straight line to the waypoint
            delta = tgt - x_now
            sub = x_now + delta * (self.cart_step / delta.norm(dim=-1, keepdim=True).clamp_min(self.cart_step))
        q_sub = gradient_ik(self.fk, self.lo, self.hi, sub, init_q=q[:, None], steps=40, lr=0.05)
        E = q.shape[0]
        if self.plan is None:
            self.plan = q.clone()
            self.plan_tgt = torch.full((E, 3), float("inf"))
            self.plan_on = torch.zeros(E, dtype=torch.bool)
        with torch.no_grad():
            miss = (self.fk(q_sub) - sub).norm(dim=-1) > 0.003
            moved = (tgt - self.plan_tgt).norm(dim=-1) > 0.01
            arrived = (x_now - tgt).norm(dim=-1) < 0.005
        # a committed global plan stays active until its waypoint is reached or the waypoint changes
        self.plan_on = self.plan_on & ~moved & ~arrived
        need = miss & ~self.plan_on
        if need.any():
            m = need.nonzero().flatten()
            saved = self.q_star
            self.q_star = None
            self.plan[m] = self._solve(q[m], tgt[m], 4 * self.iters)
            self.q_star = saved
            self.plan_tgt[m] = tgt[m]
            self.plan_on[m] = True
        q_sub = torch.where(self.plan_on[:, None], self.plan, q_sub)
        self.t += 1
        dq = (q_sub - q).clamp(-self.max_dq, self.max_dq)
        return dq, close


def feasible_tasks(body: Arm, E: int, rng: np.random.Generator, tol: float = 0.004):
    """Sample tasks whose four waypoints (object, above it, goal, above it) the true body can reach."""
    up = torch.tensor([0.0, 0.0, HOVER])
    keep_q, keep_o, keep_g = [], [], []
    while sum(len(o) for o in keep_o) < E:
        q0, obj, goal = sample_tasks(body, 4 * E, rng)
        pts = torch.cat([obj, obj + up, goal, goal + up])
        e = reach_error(body, body.fk, pts, restarts=6, steps=200).reshape(4, -1)
        ok = torch.as_tensor((e < tol).all(0))
        keep_q.append(q0[ok]); keep_o.append(obj[ok]); keep_g.append(goal[ok])
    return torch.cat(keep_q)[:E], torch.cat(keep_o)[:E], torch.cat(keep_g)[:E]
