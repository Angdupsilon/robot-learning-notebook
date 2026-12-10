"""H1 sweep: babbling budget x self-model family. Writes one CSV row per (arm, T, method)."""
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from arms import (babble, nearest_inits, nn_lookup_error, random_arm, reach_error,  # noqa: E402
                  train_chain_self_model, train_self_model)

torch.set_num_threads(4)
ARMS = range(int(sys.argv[1]) if len(sys.argv) > 1 else 20)
BUDGETS = [0.25, 0.5, 1, 2, 5, 10]
OUT = ROOT / "data" / "h1_budget.csv"
FIELDS = ["arm", "n", "reach", "T_min", "samples", "method", "median_pct", "p90_pct", "fit_s"]

done = set()
if OUT.exists():
    with OUT.open() as f:
        done = {(int(r["arm"]), float(r["T_min"]), r["method"]) for r in csv.DictReader(f)}
new = not OUT.exists()
f = OUT.open("a", newline="")
w = csv.DictWriter(f, FIELDS)
if new:
    w.writeheader()


def row(arm_i, arm, T, N, method, err, fit_s):
    w.writerow(dict(arm=arm_i, n=arm.n, reach=round(arm.reach, 4), T_min=T, samples=N, method=method,
                    median_pct=round(100 * float(np.median(err)) / arm.reach, 4),
                    p90_pct=round(100 * float(np.percentile(err, 90)) / arm.reach, 4), fit_s=round(fit_s, 1)))
    f.flush()


for i in ARMS:
    arm = random_arm(np.random.default_rng(i), name=f"arm{i}")
    tg = arm.fk(arm.sample_q(200, np.random.default_rng(1000 + i)))
    if (i, 0.0, "true_fk") not in done:
        row(i, arm, 0.0, 0, "true_fk", reach_error(arm, arm.fk, tg), 0)
    for T in BUDGETS:
        qb, xb = babble(arm, T, np.random.default_rng(2000 + i))
        init = nearest_inits(qb, xb, tg, 8)
        if (i, T, "nn_lookup") not in done:
            row(i, arm, T, len(qb), "nn_lookup", nn_lookup_error(arm, qb, xb, tg), 0)
        if (i, T, "chain") not in done:
            t = time.time(); c = train_chain_self_model(qb, xb, R=32, seed=i); s = time.time() - t
            row(i, arm, T, len(qb), "chain", reach_error(arm, c, tg, init_q=init, steps=100), s)
        if (i, T, "mlp_anchor") not in done:
            t = time.time(); m = train_self_model(qb, xb, steps=2000, seed=i); s = time.time() - t
            row(i, arm, T, len(qb), "mlp_anchor", reach_error(arm, m, tg, init_q=init, steps=100), s)
            row(i, arm, T, len(qb), "mlp_rand", reach_error(arm, m, tg), s)
    print(f"arm {i} done", flush=True)
f.close()
