"""H8: learned self-model on the MuJoCo SO-100 from RGB-D camera detections (see ../protocol.md).

usage: run.py A:B   (babbling seeds A..B-1)  ->  data/h8_camera_AA-BB.csv
"""
import csv
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "src")
from arms import gradient_ik, nearest_inits, train_chain_self_model, train_self_model  # noqa: E402
from so100 import HZ, SO100, babble, execute, sample_targets, to_t                     # noqa: E402

torch.set_num_threads(3)
A, B = map(int, sys.argv[1].split(":"))
SMOKE = os.environ.get("SMOKE") == "1"
BUDGETS = [0.25, 0.5] if SMOKE else [0.5, 1.0, 2.0, 5.0]
T = 10 if SMOKE else 200
OUT = f"data/h8_camera_{A:02d}-{B:02d}{'_smoke' if SMOKE else ''}.csv"
FIELDS = ["seed", "budget_min", "obs", "method", "samples", "median_mm", "p90_mm", "median_pct",
          "frac_inside", "inside_median_mm", "escalated", "fit_rmse_mm"]


def reach_scale(env: SO100) -> float:
    rng = np.random.default_rng(12345)
    d = []
    for _ in range(5000):
        env.reset(rng.uniform(env.lo, env.hi))
        d.append(np.linalg.norm(env.d.geom_xpos[env.mid] - env.d.xanchor[1]))
    return float(max(d))


def solve(fk, lo, hi, q_mem, x_mem, targets, k=8, esc_tol=0.003):
    q = gradient_ik(fk, lo, hi, targets, init_q=nearest_inits(q_mem, x_mem, targets, k))
    with torch.no_grad():
        r = (fk(q) - targets).norm(dim=-1)
    bad = torch.where(r > esc_tol)[0]
    if len(bad):
        q2 = gradient_ik(fk, lo, hi, targets[bad], restarts=32, steps=600, seed=1)
        with torch.no_grad():
            r2 = (fk(q2) - targets[bad]).norm(dim=-1)
        better = r2 < r[bad]
        q[bad[better]] = q2[better]
    return q.numpy(), int(len(bad))


def errors(env, qs, xT):
    reached = np.array([execute(env, qq) for qq in qs])
    return np.linalg.norm(reached - xT, axis=1)


def main():
    new = not os.path.exists(OUT)
    f = open(OUT, "a", newline="")
    w = csv.DictWriter(f, FIELDS)
    if new:
        w.writeheader()
    for s in range(A, B):
        t0 = time.time()
        env = SO100(seed=s)
        REACH = reach_scale(env)
        rng = np.random.default_rng(s)
        Q, D, X = babble(env, max(BUDGETS), rng)
        Xn = X + 0.002 * rng.standard_normal(X.shape)
        det = ~np.isnan(D[:, 0])
        bias = (D[det] - X[det]).mean(0) * 1000
        print(f"seed {s}: reach {REACH:.3f} m, detected {det.mean():.2f}, det err median "
              f"{np.median(np.linalg.norm(D[det] - X[det], axis=1)) * 1000:.2f} mm, mean bias {bias.round(2)} mm",
              flush=True)
        qT, xT = sample_targets(env, T, np.random.default_rng(1000 + s))
        targets = to_t(xT)

        def row(b, obs, method, n, e, inside, esc=0, rmse=float("nan")):
            w.writerow(dict(seed=s, budget_min=b, obs=obs, method=method, samples=n,
                            median_mm=np.median(e) * 1000, p90_mm=np.percentile(e, 90) * 1000,
                            median_pct=100 * np.median(e) / REACH, frac_inside=inside.mean(),
                            inside_median_mm=np.median(e[inside]) * 1000 if inside.any() else float("nan"),
                            escalated=esc, fit_rmse_mm=rmse * 1000))
            f.flush()

        row(0, "ceiling", "true_q", 0, errors(env, qT, xT), np.ones(T, bool))
        for b in BUDGETS:
            n = int(b * 60 * HZ)
            Qb = Q[:n]
            lo, hi = Qb.min(0), Qb.max(0)
            inside = ((qT >= lo) & (qT <= hi)).all(1)
            ok = det[:n]
            for obs, (q, x) in {"camera": (Qb[ok], D[:n][ok]), "oracle": (Qb, Xn[:n])}.items():
                q_t, x_t = to_t(q), to_t(x)
                chain = train_chain_self_model(q_t, x_t, R=32, seed=s)
                qs, esc = solve(chain, lo, hi, q_t, x_t, targets)
                row(b, obs, "chain", len(q), errors(env, qs, xT), inside, esc, chain.train_rmse)
                if obs == "camera":
                    mlp = train_self_model(q_t, x_t, seed=s)
                    qs, esc = solve(mlp, lo, hi, q_t, x_t, targets)
                    row(b, obs, "mlp_anchor", len(q), errors(env, qs, xT), inside, esc)
                    qs = nearest_inits(q_t, x_t, targets, 1)[:, 0].numpy()
                    row(b, obs, "nn_replay", len(q), errors(env, qs, xT), inside)
        print(f"seed {s} done ({time.time() - t0:.0f}s)", flush=True)
    f.close()


if __name__ == "__main__":
    main()
