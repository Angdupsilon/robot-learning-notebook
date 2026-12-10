"""EXPLORATORY diagnosis of the H4 monolithic baseline, on its training arms (300-315) only (amendment A2).
Run from SelfModel/. Output: results/monolithic_diagnosis.txt. Uses the pre-A2 run.py (commit b78f775f) for R.POL/R.NT/R.test_arm."""
import sys, importlib.util, time, numpy as np, torch, torch.nn as nn
sys.path.insert(0, "src"); torch.set_num_threads(6)
spec = importlib.util.spec_from_file_location("h4run", "experiments/h4-shared-policy/code/run.py"); R = importlib.util.module_from_spec(spec)
sys.argv = ["x", "0:0"]; spec.loader.exec_module(R)
from arms import feat
from task import TaskPolicy, WaypointInterface, feasible_tasks, policy_input, OBS_NOISE, GRASP_R, SUCCESS_R
pol = TaskPolicy(); pol.load_state_dict(torch.load(R.POL)); pol.eval()

def body_vec(arm):
    n = arm.n; pad = lambda v: np.concatenate([np.asarray(v, float), np.zeros(7 - n)])
    return torch.tensor(np.concatenate([pad(arm.a), pad(np.sin(arm.alpha)), pad(np.cos(arm.alpha)), pad(arm.d), pad(arm.offset),
                                        pad(arm.lo), pad(arm.hi), np.asarray(arm.tool, float)]), dtype=torch.float32)

def inputs(q, ee, obj, goal, holding, bvec=None):
    n = q.shape[1]; pad = lambda v: torch.cat([v, torch.zeros(v.shape[0], 7 - n)], -1)
    f = feat(q); x = [policy_input(ee, obj, goal, holding), pad(f[:, :n]), pad(f[:, n:]), pad(torch.ones(q.shape[0], n))]
    if bvec is not None: x.append(bvec.expand(q.shape[0], -1))
    return torch.cat(x, -1)

def run(arm, act, q0, obj, goal, seed, record=False, T=150):
    """Same loop as task.rollout, also recording (inputs, label, active) when record=True."""
    g = torch.Generator().manual_seed(seed); lo = torch.as_tensor(arm.lo, dtype=torch.float32); hi = torch.as_tensor(arm.hi, dtype=torch.float32)
    q, obj = q0.clone(), obj.clone(); E = q.shape[0]
    holding = torch.zeros(E, dtype=torch.bool); released = torch.zeros(E, dtype=torch.bool); rec = []
    for _ in range(T):
        with torch.no_grad(): ee_true = arm.fk(q)
        ee_seen = ee_true + OBS_NOISE * torch.randn(E, 3, generator=g); obj_seen = obj + OBS_NOISE * torch.randn(E, 3, generator=g)
        o_in = torch.where(holding[:, None], ee_seen, obj_seen)
        dq, close = act(q, ee_seen, obj_seen, goal, holding)
        if record: rec.append((q.clone(), ee_seen, o_in, goal, holding.clone(), dq, close, ~released))
        active = ~released
        q = torch.where(active[:, None], torch.minimum(torch.maximum(q + dq, lo), hi), q)
        with torch.no_grad(): ee_true = arm.fk(q)
        grab = active & ~holding & close & ((ee_true - obj).norm(dim=-1) < GRASP_R); drop = active & holding & ~close
        holding = (holding | grab) & ~drop; released = released | drop
        obj = torch.where(holding[:, None], ee_true, obj)
    err = (obj - goal).norm(dim=-1)
    return (released & (err < SUCCESS_R)).float().mean().item(), rec

t = time.time(); demos = {}
for s in range(300, 316):
    arm = R.test_arm(s); q0, obj, goal = feasible_tasks(arm, R.NT, np.random.default_rng(7000 + s))
    sr, rec = run(arm, WaypointInterface(pol, arm.fk, arm.lo, arm.hi, seed=s), q0, obj, goal, s, record=True)
    demos[s] = rec
print(f"demos collected {time.time()-t:.0f}s", flush=True)
# demos were saved to data/h4_demos_diag.pt (local scratch, deleted)

def dataset(arms, active_only, cond):
    X, Y = [], []
    for s in arms:
        arm = R.test_arm(s); bv = body_vec(arm) if cond else None; n = arm.n
        for (q, ee, o, g, h, dq, c, act) in demos[s]:
            m = act if active_only else torch.ones_like(act)
            if m.any():
                X.append(inputs(q[m], ee[m], o[m], g[m], h[m], bv))
                Y.append(torch.cat([dq[m], torch.zeros(int(m.sum()), 7 - n), c[m].float()[:, None]], -1))
    return torch.cat(X).detach(), torch.cat(Y).detach()

def train(X, Y, steps=8000, seed=0):
    torch.manual_seed(seed); w = 512
    net = nn.Sequential(nn.Linear(X.shape[1], w), nn.SiLU(), nn.Linear(w, w), nn.SiLU(), nn.Linear(w, w), nn.SiLU(), nn.Linear(w, w), nn.SiLU(), nn.Linear(w, 8))
    mu, sd = X.mean(0), X.std(0).clamp_min(1e-3)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-5); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        i = torch.randint(0, len(X), (2048,)); out = net((X[i] - mu) / sd)
        loss = ((out[:, :7] - Y[i, :7]) ** 2).sum(-1).mean() / 0.15 ** 2 + nn.functional.binary_cross_entropy_with_logits(out[:, 7], Y[i, 7])
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return lambda x: net((x - mu) / sd), loss.item()

def actor(f, bv):
    def act(q, ee, o_seen, goal, holding):
        with torch.no_grad(): out = f(inputs(q, ee, torch.where(holding[:, None], ee, o_seen), goal, holding, bv))
        return out[:, :q.shape[1]].clamp(-0.15, 0.15), out[:, 7] > 0
    return act

def evaluate(f, cond, arms=(300, 301, 302, 303)):
    res = []
    for s in arms:
        arm = R.test_arm(s); q0, obj, goal = feasible_tasks(arm, R.NT, np.random.default_rng(1 + s))
        res.append(run(arm, actor(f, body_vec(arm) if cond else None), q0, obj, goal, s)[0])
    return np.round(res, 2)

for name, arms, act_only, cond, ev in [("V0 all steps, 16 arms", range(300, 316), False, False, (300, 301, 302, 303)),
                                        ("V1 active only, 16 arms", range(300, 316), True, False, (300, 301, 302, 303)),
                                        ("V2 active only, arm 300 only", [300], True, False, (300,)),
                                        ("V3 active only, 16 arms, body-conditioned", range(300, 316), True, True, (300, 301, 302, 303))]:
    t = time.time(); X, Y = dataset(arms, act_only, cond); f, l = train(X, Y)
    print(f"{name}: {len(X)} samples, loss {l:.3f}, success on {list(ev)} = {evaluate(f, cond, ev)}  ({time.time()-t:.0f}s)", flush=True)
