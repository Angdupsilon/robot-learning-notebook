"""H4 sweep. usage:
  run.py prep          train the shared task policy and the monolithic joint-space policy (once)
  run.py A:B           evaluate test arms 100+A .. 100+B-1
"""
import copy
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from arms import (attach_tool, babble, feat, random_arm, train_chain_self_model,  # noqa: E402
                  train_self_model)
from task import (TaskPolicy, WaypointInterface, feasible_tasks, policy_input, rollout,  # noqa: E402
                  train_task_policy)

torch.set_num_threads(3)
POL = ROOT / "data" / "h4_task_policy.pt"
MONO = ROOT / "data" / "h4_monolithic.pt"
NT = 40


def test_arm(i):
    rng = np.random.default_rng(i)
    return random_arm(rng, n=int(rng.integers(5, 8)), name=f"arm{i}")


class Monolithic(nn.Module):
    """Joint-space policy: task features + joint state (padded to 7, with mask) -> dq (7) + close logit."""

    def __init__(self, w=512):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(14 + 14 + 7, w), nn.SiLU(), nn.Linear(w, w), nn.SiLU(),
                                 nn.Linear(w, w), nn.SiLU(), nn.Linear(w, w), nn.SiLU(), nn.Linear(w, 8))

    @staticmethod
    def inputs(q, ee, obj, goal, holding):
        n = q.shape[1]
        pad = lambda v: torch.cat([v, torch.zeros(v.shape[0], 7 - n)], -1)
        f = feat(q)
        sc = torch.cat([pad(f[:, :n]), pad(f[:, n:])], -1)
        mask = pad(torch.ones(q.shape[0], n))
        return torch.cat([policy_input(ee, obj, goal, holding), sc, mask], -1)

    def forward(self, q, ee, obj, goal, holding):
        return self.net(self.inputs(q, ee, obj, goal, holding))


def mono_actor(model):
    def act(q, ee_seen, obj_seen, goal, holding):
        with torch.no_grad():
            out = model(q, ee_seen, torch.where(holding[:, None], ee_seen, obj_seen), goal, holding)
        return out[:, :q.shape[1]].clamp(-0.15, 0.15), out[:, 7] > 0
    return act


class Recorder:
    """Wraps an actor to log (inputs, dq, close) for behaviour cloning."""

    def __init__(self, inner):
        self.inner, self.X, self.Y = inner, [], []

    def __call__(self, q, ee_seen, obj_seen, goal, holding):
        dq, close = self.inner(q, ee_seen, obj_seen, goal, holding)
        n = q.shape[1]
        self.X.append(Monolithic.inputs(q, ee_seen, torch.where(holding[:, None], ee_seen, obj_seen), goal, holding))
        self.Y.append(torch.cat([dq, torch.zeros(q.shape[0], 7 - n), close.float()[:, None]], -1))
        return dq, close


def prep():
    t = time.time()
    pol = train_task_policy(steps=3000, B=4096, seed=0)
    torch.save(pol.state_dict(), POL)
    print(f"task policy {time.time() - t:.0f}s", flush=True)
    X, Y = [], []
    for s in range(300, 316):
        arm = test_arm(s)
        q0, obj, goal = feasible_tasks(arm, NT, np.random.default_rng(7000 + s))  # demo tasks differ from eval tasks
        rec = Recorder(WaypointInterface(pol, arm.fk, arm.lo, arm.hi, seed=s))
        ok, _ = rollout(arm, rec, q0, obj, goal, seed=s)
        X.append(torch.cat(rec.X)); Y.append(torch.cat(rec.Y))
        print(f"demos arm {s}: expert success {ok.mean():.2f}", flush=True)
    X, Y = torch.cat(X).detach(), torch.cat(Y).detach()
    torch.manual_seed(0)
    mono = Monolithic()
    opt = torch.optim.AdamW(mono.parameters(), lr=1e-3, weight_decay=1e-5)
    steps = 8000
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        i = torch.randint(0, len(X), (2048,))
        out = mono.net(X[i])
        loss = ((out[:, :7] - Y[i, :7]) ** 2).sum(-1).mean() / 0.15 ** 2 \
            + nn.functional.binary_cross_entropy_with_logits(out[:, 7], Y[i, 7])
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    torch.save(mono.state_dict(), MONO)
    print(f"monolithic trained on {len(X)} samples, final loss {loss.item():.4f}", flush=True)


def evaluate(A, B):
    pol = TaskPolicy(); pol.load_state_dict(torch.load(POL)); pol.eval()
    mono = Monolithic(); mono.load_state_dict(torch.load(MONO)); mono.eval()
    out = ROOT / "data" / f"h4_shared_policy_{A:02d}-{B:02d}.csv"
    f = out.open("w", newline="")
    w = csv.DictWriter(f, ["arm", "n", "condition", "success", "obj_goal_err_mm_med"])
    w.writeheader()
    ids = list(range(100 + A, 100 + B))
    if A == 0:
        ids = [300, 301, 302, 303] + ids          # monolithic_train sanity arms go with the first worker
    for i in ids:
        arm = test_arm(i)
        q0, obj, goal = feasible_tasks(arm, NT, np.random.default_rng(1 + i))

        def row(cond, act, body=arm):
            ok, err = rollout(body, act, q0, obj, goal, seed=i)
            w.writerow(dict(arm=i, n=arm.n, condition=cond, success=round(float(ok.mean()), 3),
                            obj_goal_err_mm_med=round(1000 * float(np.median(err)), 1)))
            f.flush()

        if i >= 300:
            row("monolithic_train", mono_actor(mono))
            continue
        row("true_fk", WaypointInterface(pol, arm.fk, arm.lo, arm.hi, seed=i))
        row("monolithic", mono_actor(mono))
        q5, x5 = babble(arm, 5, np.random.default_rng(2000 + i))
        lo5, hi5 = q5.min(0).values.numpy(), q5.max(0).values.numpy()
        c5 = train_chain_self_model(q5, x5, R=32, seed=i)
        row("chain_5min", WaypointInterface(pol, c5, lo5, hi5, q_mem=q5, x_mem=x5, seed=i))
        q1, x1 = q5[:600], x5[:600]
        c1 = train_chain_self_model(q1, x1, R=32, seed=i)
        row("chain_1min", WaypointInterface(pol, c1, q1.min(0).values.numpy(), q1.max(0).values.numpy(),
                                            q_mem=q1, x_mem=x1, seed=i))
        m5 = train_self_model(q5, x5, steps=2000, seed=i)
        row("mlp_5min", WaypointInterface(pol, m5, lo5, hi5, q_mem=q5, x_mem=x5, seed=i))
        # body change: an 8 cm tool on the last link
        body = attach_tool(arm, [0.08, 0.0, 0.0])
        q0, obj, goal = feasible_tasks(body, NT, np.random.default_rng(5000 + i))
        row("tool:true_new", WaypointInterface(pol, body.fk, body.lo, body.hi, seed=i), body)
        row("tool:stale_urdf", WaypointInterface(pol, arm.fk, arm.lo, arm.hi, seed=i), body)
        row("tool:stale_urdf_bc", WaypointInterface(pol, arm.fk, arm.lo, arm.hi, bias_correct=True, seed=i), body)
        qn, xn = babble(body, 0.25, np.random.default_rng(6000 + i))
        ft = train_chain_self_model(qn, xn, steps=300, lr=5e-3, seed=i, model=copy.deepcopy(c5).train())
        with torch.no_grad():
            mem_q = torch.cat([q5, qn]); mem_x = ft(mem_q)
        row("tool:chain_ft", WaypointInterface(pol, ft, lo5, hi5, q_mem=mem_q, x_mem=mem_x, seed=i), body)
        print(f"arm {i} done", flush=True)
    f.close()


if __name__ == "__main__":
    if sys.argv[1] == "prep":
        prep()
    else:
        evaluate(*(int(v) for v in sys.argv[1].split(":")))
