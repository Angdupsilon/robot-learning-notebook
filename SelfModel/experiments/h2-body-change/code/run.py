"""H2 sweep: body change x adaptation budget. One CSV row per (arm, change, K, method)."""
import copy
import csv
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from arms import (attach_tool, babble, execute, extend_link, gradient_ik, lock_joint,  # noqa: E402
                  random_arm, reach_error, train_chain_self_model)

torch.set_num_threads(3)
A, B = (int(v) for v in (sys.argv[1] if len(sys.argv) > 1 else "0:20").split(":"))
ARMS = range(A, B)
KS = [0.1, 0.25, 0.5, 1, 2]
OUT = ROOT / "data" / f"h2_body_change_{A:02d}-{B:02d}.csv"
FIELDS = ["arm", "n", "reach", "change", "K_min", "method", "median_pct", "p90_pct"]

done = set()
if OUT.exists():
    with OUT.open() as f:
        done = {(int(r["arm"]), r["change"]) for r in csv.DictReader(f)}
new = not OUT.exists()
f = OUT.open("a", newline="")
w = csv.DictWriter(f, FIELDS)
if new:
    w.writeheader()


def anchored(model, q_mem, targets, lo, hi, k=8):
    """IK seeded from remembered configs, with their positions re-predicted by `model`."""
    with torch.no_grad():
        x_mem = model(q_mem)
    idx = torch.cdist(targets, x_mem).topk(k, largest=False).indices
    return gradient_ik(model, lo, hi, targets, init_q=q_mem[idx], steps=100)


for i in ARMS:
    rng = np.random.default_rng(i)
    arm = random_arm(rng, name=f"arm{i}")
    q0, x0 = babble(arm, 5, np.random.default_rng(2000 + i))
    pre = train_chain_self_model(q0, x0, R=32, seed=i)
    crng = np.random.default_rng(3000 + i)
    lengths = np.hypot(arm.a, arm.d)
    changes = {
        "link": extend_link(arm, 1 + int(np.argmax(lengths[1:])), 0.05),
        "tool": attach_tool(arm, [0.08, 0.0, 0.0]),
        "lock": lock_joint(arm, int(crng.integers(1, arm.n)), 0.0),
    }
    for cname, body in changes.items():
        if (i, cname) in done:
            continue
        tg = body.fk(body.sample_q(200, np.random.default_rng(4000 + i)))

        def row(K, method, err):
            w.writerow(dict(arm=i, n=arm.n, reach=round(body.reach, 4), change=cname, K_min=K, method=method,
                            median_pct=round(100 * float(np.median(err)) / body.reach, 4),
                            p90_pct=round(100 * float(np.percentile(err, 90)) / body.reach, 4)))

        old_lo, old_hi = q0.min(0).values.numpy(), q0.max(0).values.numpy()
        row(0, "true_new", reach_error(body, body.fk, tg))
        row(0, "stale_urdf", reach_error(body, arm.fk, tg, lo=arm.lo, hi=arm.hi))
        row(0, "stale_chain", execute(body, anchored(pre, q0, tg, old_lo, old_hi), tg))
        for K in KS:
            qn, xn = babble(body, K, np.random.default_rng(5000 + i + int(K * 100)))
            new_lo, new_hi = qn.min(0).values.numpy(), qn.max(0).values.numpy()
            # fine-tune: start from every pre-change restart, refit on new data only
            ft = train_chain_self_model(qn, xn, steps=300, lr=5e-3, seed=i, model=copy.deepcopy(pre).train())
            # locked joints: what the encoders saw recently defines the usable range
            lo_ft = np.where(new_hi - new_lo < 1e-2, new_lo, np.minimum(old_lo, new_lo))
            hi_ft = np.where(new_hi - new_lo < 1e-2, new_hi, np.maximum(old_hi, new_hi))
            mem = torch.cat([q0.clamp(torch.as_tensor(lo_ft, dtype=torch.float32),
                                      torch.as_tensor(hi_ft, dtype=torch.float32)), qn])
            row(K, "chain_ft", execute(body, anchored(ft, mem, tg, lo_ft, hi_ft), tg))
            sc = train_chain_self_model(qn, xn, R=32, seed=i)
            row(K, "chain_scratch", execute(body, anchored(sc, qn, tg, new_lo, new_hi), tg))
        f.flush()
    print(f"arm {i} done", flush=True)
f.close()
