"""H4 sweep. usage:
  run.py prep          train the shared task policy (once; the locked checkpoint is committed as data/h4_task_policy.pt)
  run.py A:B           evaluate test arms 100+A .. 100+B-1
Amendment A2: the monolithic joint-space baseline is reported as not working and is not run.
"""
import copy
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from arms import attach_tool, babble, random_arm, train_chain_self_model, train_self_model  # noqa: E402
from task import TaskPolicy, WaypointInterface, feasible_tasks, rollout, train_task_policy  # noqa: E402

torch.set_num_threads(3)
POL = ROOT / "data" / "h4_task_policy.pt"
NT = 40


def test_arm(i):
    rng = np.random.default_rng(i)
    return random_arm(rng, n=int(rng.integers(5, 8)), name=f"arm{i}")


def prep():
    t = time.time()
    pol = train_task_policy(steps=3000, B=4096, seed=0)
    torch.save(pol.state_dict(), POL)
    print(f"task policy {time.time() - t:.0f}s", flush=True)


def evaluate(A, B):
    pol = TaskPolicy(); pol.load_state_dict(torch.load(POL)); pol.eval()
    out = ROOT / "data" / f"h4_shared_policy_{A:02d}-{B:02d}.csv"
    f = out.open("w", newline="")
    w = csv.DictWriter(f, ["arm", "n", "condition", "success", "obj_goal_err_mm_med"])
    w.writeheader()
    for i in range(100 + A, 100 + B):
        arm = test_arm(i)
        q0, obj, goal = feasible_tasks(arm, NT, np.random.default_rng(1 + i))

        def row(cond, act, body=arm):
            ok, err = rollout(body, act, q0, obj, goal, seed=i)
            w.writerow(dict(arm=i, n=arm.n, condition=cond, success=round(float(ok.mean()), 3),
                            obj_goal_err_mm_med=round(1000 * float(np.median(err)), 1)))
            f.flush()

        q5, x5 = babble(arm, 5, np.random.default_rng(2000 + i))
        lo5, hi5 = q5.min(0).values.numpy(), q5.max(0).values.numpy()
        with torch.no_grad():                    # amendment A1: the ceiling gets the same anchors (own model)
            x5_true = arm.fk(q5)
        row("true_fk", WaypointInterface(pol, arm.fk, arm.lo, arm.hi, q_mem=q5, x_mem=x5_true, seed=i))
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
        qn, xn = babble(body, 0.25, np.random.default_rng(6000 + i))
        mem_q = torch.cat([q5, qn])
        with torch.no_grad():                    # amendment A1: same remembered configs, own model's positions
            x_new, x_old = body.fk(mem_q), arm.fk(mem_q)
        row("tool:true_new", WaypointInterface(pol, body.fk, body.lo, body.hi, q_mem=mem_q, x_mem=x_new, seed=i), body)
        row("tool:stale_urdf", WaypointInterface(pol, arm.fk, arm.lo, arm.hi, q_mem=mem_q, x_mem=x_old, seed=i), body)
        row("tool:stale_urdf_bc", WaypointInterface(pol, arm.fk, arm.lo, arm.hi, q_mem=mem_q, x_mem=x_old,
                                                    bias_correct=True, seed=i), body)
        ft = train_chain_self_model(qn, xn, steps=300, lr=5e-3, seed=i, model=copy.deepcopy(c5).train())
        with torch.no_grad():
            mem_x = ft(mem_q)
        row("tool:chain_ft", WaypointInterface(pol, ft, lo5, hi5, q_mem=mem_q, x_mem=mem_x, seed=i), body)
        print(f"arm {i} done", flush=True)
    f.close()


if __name__ == "__main__":
    if sys.argv[1] == "prep":
        prep()
    else:
        evaluate(*(int(v) for v in sys.argv[1].split(":")))
