"""H6 sweep: unmodelled effects x self-model family. One CSV row per (arm, level, method)."""
import csv
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from arms import (Imperfect, babble_imperfect, execute_imperfect, gradient_ik, nearest_inits,  # noqa: E402
                  random_arm, train_chain_self_model, train_residual, train_self_model)

torch.set_num_threads(3)
A, B = (int(v) for v in (sys.argv[1] if len(sys.argv) > 1 else "0:20").split(":"))
LEVELS = {"L0": (0.0, 0.0), "L1": (0.02, 0.5), "L2": (0.05, 1.0), "L3": (0.10, 2.0)}
OUT = ROOT / "data" / f"h6_mismatch_{A:02d}-{B:02d}.csv"
FIELDS = ["arm", "n", "reach", "level", "sag", "backlash_deg", "method", "median_pct", "p90_pct"]

done = set()
if OUT.exists():
    with OUT.open() as f:
        done = {(int(r["arm"]), r["level"]) for r in csv.DictReader(f)}
new = not OUT.exists()
f = OUT.open("a", newline="")
w = csv.DictWriter(f, FIELDS)
if new:
    w.writeheader()

for i in range(A, B):
    arm = random_arm(np.random.default_rng(i), name=f"arm{i}")
    for lv, (sag, bl) in LEVELS.items():
        if (i, lv) in done:
            continue
        body = Imperfect(arm, sag=sag, backlash=np.deg2rad(bl))
        with torch.no_grad():
            tg = body.fk(arm.sample_q(200, np.random.default_rng(1000 + i)))
        qb, xb = babble_imperfect(body, 5, np.random.default_rng(2000 + i))
        init = nearest_inits(qb, xb, tg, 8)

        def row(method, q):
            err = execute_imperfect(body, q, tg, seed=i)
            w.writerow(dict(arm=i, n=arm.n, reach=round(arm.reach, 4), level=lv, sag=sag, backlash_deg=bl,
                            method=method, median_pct=round(100 * float(np.median(err)) / arm.reach, 4),
                            p90_pct=round(100 * float(np.percentile(err, 90)) / arm.reach, 4)))

        ik = lambda fk, **kw: gradient_ik(fk, arm.lo, arm.hi, tg, **kw)
        row("oracle", ik(lambda q: body.fk(q)))
        row("nominal_urdf", ik(arm.fk))
        row("nn_lookup", init[:, 0])
        chain = train_chain_self_model(qb, xb, R=32, seed=i)
        row("chain", ik(chain, init_q=init, steps=100))
        hyb = train_residual(chain, qb, xb, seed=i)
        row("hybrid", ik(hyb, init_q=init, steps=100))
        mlp = train_self_model(qb, xb, steps=2000, seed=i)
        row("mlp_anchor", ik(mlp, init_q=init, steps=100))
        f.flush()
    print(f"arm {i} done", flush=True)
f.close()
