"""H2.1 (EXPLORATORY): re-fitting after a body change with a sparse-change (L1) prior. (see ../protocol.md)

usage: run.py A:B  -> data/h2x_sparse_AA-BB.csv   (H2 arms A..B-1, H2 seeds). SMOKE=1: arm A, link, K = 1.
"""
import copy
import csv
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from arms import (attach_tool, babble, execute, extend_link, gradient_ik, lock_joint, random_arm,  # noqa: E402
                  train_chain_self_model)
from calib import chain_from_theta, fk_theta, lm_fit, theta_from_chain  # noqa: E402

torch.set_num_threads(3)
A, B = (int(v) for v in sys.argv[1].split(":"))
SMOKE = os.environ.get("SMOKE") == "1"
KS = [0.1, 0.25, 0.5, 1, 2]                    # = H2
LAMS = [1e-5, 1e-4, 1e-3]                      # L1 weight per sample, per unit change (m or rad)
PIN = 1e-2


def lm_l1(theta_prior, theta_start, q, x, lam, iters=100, eps=1e-4, tol=1e-9):
    """min  sum |r|^2 + N*lam*sum |theta - theta_prior|  by Levenberg-Marquardt on an IRLS-reweighted penalty
    (|d| ~ d^2/(|d_k| + eps)). Starts from theta_start (the unpenalised fit), so changed parameters are already
    away from the prior and the reweighting shrinks the rest."""
    q, x = q.double(), x.double()
    th, N = theta_start.clone(), len(x)

    def resid(v):
        return (fk_theta(v, q) - x).reshape(-1)

    def objective(v, r):
        return float(r @ r) + N * lam * float((v - theta_prior).abs().sum())

    r = resid(th)
    cost, mu, it = objective(th, r), 1e-3, 0
    for it in range(1, iters + 1):
        J = torch.func.jacfwd(resid)(th)
        wv = N * lam / ((th - theta_prior).abs() + eps)
        A_ = J.T @ J + torch.diag(wv)
        g = J.T @ r + wv * (th - theta_prior)
        D = torch.diag(torch.diag(A_) + 1e-9 * float(torch.diag(A_).max()))
        improved = False
        while mu < 1e10:
            step = torch.linalg.solve(A_ + mu * D, -g)
            r_new = resid(th + step)
            c_new = objective(th + step, r_new)
            if c_new < cost:
                rel = (cost - c_new) / max(cost, 1e-30)
                th, r, cost, mu, improved = th + step, r_new, c_new, max(mu / 10, 1e-12), True
                break
            mu *= 10
        if not improved or rel < tol:
            break
    return th, it


def anchored(model, q_mem, targets, lo, hi, k=8):
    """H2's IK: seeded from remembered configs, their positions re-predicted by `model`."""
    with torch.no_grad():
        x_mem = model(q_mem)
    idx = torch.cdist(targets, x_mem).topk(k, largest=False).indices
    return gradient_ik(model, lo, hi, targets, init_q=q_mem[idx], steps=100)


out = ROOT / "data" / f"h2x_sparse_{A:02d}-{B:02d}{'_smoke' if SMOKE else ''}.csv"
f = out.open("w", newline="")
w = csv.DictWriter(f, ["arm", "n", "reach", "change", "K_min", "method", "median_pct", "p90_pct", "n_changed",
                       "lm_iters"])
w.writeheader()
for i in range(A, A + 1 if SMOKE else B):
    arm = random_arm(np.random.default_rng(i), name=f"arm{i}")
    q0, x0 = babble(arm, 5, np.random.default_rng(2000 + i))                       # = H2
    pre = train_chain_self_model(q0, x0, R=32, seed=i)
    th_pre = theta_from_chain(pre)
    old_lo, old_hi = q0.min(0).values.numpy(), q0.max(0).values.numpy()
    crng = np.random.default_rng(3000 + i)
    lengths = np.hypot(arm.a, arm.d)
    changes = {"link": extend_link(arm, 1 + int(np.argmax(lengths[1:])), 0.05),
               "tool": attach_tool(arm, [0.08, 0.0, 0.0]),
               "lock": lock_joint(arm, int(crng.integers(1, arm.n)), 0.0)}

    def row(body, cname, K, method, err, n_changed=None, its=None):
        w.writerow(dict(arm=i, n=arm.n, reach=round(body.reach, 4), change=cname, K_min=K, method=method,
                        median_pct=round(100 * float(np.median(err)) / body.reach, 4),
                        p90_pct=round(100 * float(np.percentile(err, 90)) / body.reach, 4),
                        n_changed=n_changed, lm_iters=its))

    tg0 = arm.fk(arm.sample_q(200, np.random.default_rng(4000 + i)))
    row(arm, "none", 0, "pre_change_chain", execute(arm, anchored(pre, q0, tg0, old_lo, old_hi), tg0))
    for cname, body in (list(changes.items())[:1] if SMOKE else changes.items()):
        tg = body.fk(body.sample_q(200, np.random.default_rng(4000 + i)))          # = H2
        for K in ([1] if SMOKE else KS):
            qn, xn = babble(body, K, np.random.default_rng(5000 + i + int(K * 100)))  # = H2
            new_lo, new_hi = qn.min(0).values.numpy(), qn.max(0).values.numpy()
            pinned = new_hi - new_lo < PIN
            lo_ft = np.where(pinned, new_lo, np.minimum(old_lo, new_lo))
            hi_ft = np.where(pinned, new_hi, np.maximum(old_hi, new_hi))
            mem = torch.cat([q0.clamp(torch.as_tensor(lo_ft, dtype=torch.float32),
                                      torch.as_tensor(hi_ft, dtype=torch.float32)), qn])

            def ev(model):
                return execute(body, anchored(model, mem, tg, lo_ft, hi_ft), tg)

            ft = train_chain_self_model(qn, xn, steps=300, lr=5e-3, seed=i, model=copy.deepcopy(pre).train())
            row(body, cname, K, "chain_ft", ev(ft))                                  # = H2
            th_lm, _, its = lm_fit(th_pre, qn, xn)                                   # = H9 calib_chain
            nch = lambda th: int(((th - th_pre).abs() > 1e-3).sum())
            row(body, cname, K, "lm", ev(chain_from_theta(th_lm, arm.n)), nch(th_lm), its)
            for lam in LAMS:
                th, its = lm_l1(th_pre, th_lm, qn, xn, lam)
                row(body, cname, K, f"lm_l1_{lam:g}", ev(chain_from_theta(th, arm.n)), nch(th), its)
            f.flush()
    print(f"arm {i} done", flush=True)
f.close()
