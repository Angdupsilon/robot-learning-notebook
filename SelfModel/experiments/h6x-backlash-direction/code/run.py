"""H6.1 (EXPLORATORY): does knowing the approach direction remove H6's backlash floor? (see ../protocol.md)

usage: run.py A:B  -> data/h6x_backlash_AA-BB.csv   (H6 arms A..B-1, H6 seeds and levels). SMOKE=1: arm A, L3.
"""
import csv
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from arms import (Imperfect, babble_imperfect, execute_imperfect, feat, gradient_ik, nearest_inits,  # noqa: E402
                  random_arm, train_chain_self_model, train_residual)

torch.set_num_threads(3)
A, B = (int(v) for v in sys.argv[1].split(":"))
SMOKE = os.environ.get("SMOKE") == "1"
LEVELS = {"L0": (0.0, 0.0), "L1": (0.02, 0.5), "L2": (0.05, 1.0), "L3": (0.10, 2.0)}   # = H6


class DirResidual(nn.Module):
    """H6's chain + residual, but the residual also sees each joint's last motion direction (-1, 0, +1)."""

    def __init__(self, chain, n, width=128):
        super().__init__()
        self.chain = chain
        self.res = nn.Sequential(nn.Linear(3 * n, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
                                 nn.Linear(width, 3))
        nn.init.zeros_(self.res[-1].weight)
        nn.init.zeros_(self.res[-1].bias)

    def forward(self, q, direction):
        return self.chain(q) + self.res(torch.cat([feat(q), direction], -1))


def train_dir_residual(chain, q, d, x, steps=1500, lr=1e-3, wd=1e-3, seed=0):
    """Same recipe as arms.train_residual (frozen chain, AdamW, cosine), plus the direction input."""
    torch.manual_seed(seed)
    for p in chain.parameters():
        p.requires_grad_(False)
    m = DirResidual(chain, q.shape[1])
    opt = torch.optim.AdamW(m.res.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        idx = torch.randint(0, len(q), (min(512, len(q)),))
        loss = ((m(q[idx], d[idx]) - x[idx]) ** 2).sum(-1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    return m.eval()


out = ROOT / "data" / f"h6x_backlash_{A:02d}-{B:02d}{'_smoke' if SMOKE else ''}.csv"
f = out.open("w", newline="")
w = csv.DictWriter(f, ["arm", "n", "reach", "level", "method", "approach", "median_pct", "p90_pct"])
w.writeheader()
for i in range(A, A + 1 if SMOKE else B):
    arm = random_arm(np.random.default_rng(i), name=f"arm{i}")
    lo, hi = torch.as_tensor(arm.lo, dtype=torch.float32), torch.as_tensor(arm.hi, dtype=torch.float32)
    for lv, (sag, bl) in (list(LEVELS.items())[3:] if SMOKE else LEVELS.items()):
        body = Imperfect(arm, sag=sag, backlash=np.deg2rad(bl))
        with torch.no_grad():
            tg = body.fk(arm.sample_q(200, np.random.default_rng(1000 + i)))          # = H6
        qb, xb = babble_imperfect(body, 5, np.random.default_rng(2000 + i))           # = H6
        db = torch.sign(torch.diff(qb, dim=0, prepend=qb[:1]))                          # the directions babbling saw
        init = nearest_inits(qb, xb, tg, 8)
        plus = torch.ones(1, arm.n)

        def row(method, approach, err):
            w.writerow(dict(arm=i, n=arm.n, reach=round(arm.reach, 4), level=lv, method=method, approach=approach,
                            median_pct=round(100 * float(np.median(err)) / arm.reach, 4),
                            p90_pct=round(100 * float(np.percentile(err, 90)) / arm.reach, 4)))

        def fixed(q):                       # unidirectional approach: every joint arrives moving upward
            with torch.no_grad():
                return (body.fk(q.clamp(lo, hi), plus.expand_as(q)) - tg).norm(dim=-1).numpy()

        q_o = gradient_ik(lambda q: body.fk(q), arm.lo, arm.hi, tg)                    # = H6 oracle
        row("oracle", "random", execute_imperfect(body, q_o, tg, seed=i))
        q_od = gradient_ik(lambda q: body.fk(q, plus.expand_as(q)), arm.lo, arm.hi, tg)
        row("oracle_dir", "fixed", fixed(q_od))
        chain = train_chain_self_model(qb, xb, R=32, seed=i)
        hyb = train_residual(chain, qb, xb, seed=i)                                     # = H6 hybrid
        q_h = gradient_ik(hyb, arm.lo, arm.hi, tg, init_q=init, steps=100)
        row("hybrid", "random", execute_imperfect(body, q_h, tg, seed=i))
        row("hybrid", "fixed", fixed(q_h))
        hd = train_dir_residual(chain, qb, db, xb, seed=i)
        q_d = gradient_ik(lambda q: hd(q, plus.expand_as(q)), arm.lo, arm.hi, tg, init_q=init, steps=100)
        row("hybrid_dir", "fixed", fixed(q_d))
        f.flush()
    print(f"arm {i} done", flush=True)
f.close()
