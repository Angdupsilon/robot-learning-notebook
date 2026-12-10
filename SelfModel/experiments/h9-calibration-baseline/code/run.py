"""H9: is the learned self-model just kinematic calibration? (see ../protocol.md)

usage: run.py h6 A:B   -> data/h9_calib_h6_AA-BB.csv   (H6 setup: sag/backlash, arms A..B-1)
       run.py h2 A:B   -> data/h9_calib_h2_AA-BB.csv   (H2 setup: body changes, arms A..B-1)
SMOKE=1: first arm only, one level / one change and K.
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
from arms import (Imperfect, attach_tool, babble, babble_imperfect, execute, execute_imperfect,  # noqa: E402
                  extend_link, gradient_ik, lock_joint, nearest_inits, random_arm, train_chain_self_model,
                  train_residual)
from calib import calibrate, theta_from_arm, theta_from_chain  # noqa: E402

torch.set_num_threads(3)
SETUP = sys.argv[1]
A, B = (int(v) for v in sys.argv[2].split(":"))
SMOKE = os.environ.get("SMOKE") == "1"
SUF = "_smoke" if SMOKE else ""
LEVELS = {"L0": (0.0, 0.0), "L1": (0.02, 0.5), "L2": (0.05, 1.0), "L3": (0.10, 2.0)}   # = H6
KS = [0.1, 0.25, 0.5, 1, 2]                                                              # = H2
PIN = 1e-2


def pct(err, reach):
    return round(100 * float(np.median(err)) / reach, 4), round(100 * float(np.percentile(err, 90)) / reach, 4)


def run_h6():
    out = ROOT / "data" / f"h9_calib_h6_{A:02d}-{B:02d}{SUF}.csv"
    f = out.open("w", newline="")
    w = csv.DictWriter(f, ["arm", "n", "reach", "level", "method", "median_pct", "p90_pct", "fit_rmse_mm", "lm_iters"])
    w.writeheader()
    for i in range(A, A + 1 if SMOKE else B):
        arm = random_arm(np.random.default_rng(i), name=f"arm{i}")
        for lv, (sag, bl) in (list(LEVELS.items())[2:3] if SMOKE else LEVELS.items()):
            body = Imperfect(arm, sag=sag, backlash=np.deg2rad(bl))
            with torch.no_grad():
                tg = body.fk(arm.sample_q(200, np.random.default_rng(1000 + i)))
            qb, xb = babble_imperfect(body, 5, np.random.default_rng(2000 + i))
            init = nearest_inits(qb, xb, tg, 8)

            def row(method, model):
                q = gradient_ik(model, arm.lo, arm.hi, tg, init_q=init, steps=100)   # same IK for every model
                med, p90 = pct(execute_imperfect(body, q, tg, seed=i), arm.reach)
                rm = getattr(model, "train_rmse", None)
                w.writerow(dict(arm=i, n=arm.n, reach=round(arm.reach, 4), level=lv, method=method, median_pct=med,
                                p90_pct=p90, fit_rmse_mm=None if rm is None else round(1000 * rm, 3),
                                lm_iters=getattr(model, "lm_iters", None)))

            row("nominal_urdf", arm.fk)
            cal = calibrate(theta_from_arm(arm), qb, xb)
            row("calib_urdf", cal)
            chain = train_chain_self_model(qb, xb, R=32, seed=i)
            row("chain", chain)
            row("calib_chain", calibrate(theta_from_chain(chain), qb, xb))
            row("hybrid", train_residual(chain, qb, xb, seed=i))
            row("calib_urdf_residual", train_residual(cal, qb, xb, seed=i))
            f.flush()
        print(f"arm {i} done", flush=True)
    f.close()


def anchored(model, q_mem, targets, lo, hi, k=8):
    """H2's IK: seeded from remembered configs, their positions re-predicted by `model`."""
    with torch.no_grad():
        x_mem = model(q_mem)
    idx = torch.cdist(targets, x_mem).topk(k, largest=False).indices
    return gradient_ik(model, lo, hi, targets, init_q=q_mem[idx], steps=100)


def run_h2():
    out = ROOT / "data" / f"h9_calib_h2_{A:02d}-{B:02d}{SUF}.csv"
    f = out.open("w", newline="")
    w = csv.DictWriter(f, ["arm", "n", "reach", "change", "K_min", "method", "median_pct", "p90_pct", "fit_rmse_mm",
                           "lm_iters"])
    w.writeheader()
    for i in range(A, A + 1 if SMOKE else B):
        arm = random_arm(np.random.default_rng(i), name=f"arm{i}")
        q0, x0 = babble(arm, 5, np.random.default_rng(2000 + i))                   # = H2
        pre = train_chain_self_model(q0, x0, R=32, seed=i)
        old_lo, old_hi = q0.min(0).values.numpy(), q0.max(0).values.numpy()
        crng = np.random.default_rng(3000 + i)
        lengths = np.hypot(arm.a, arm.d)
        changes = {
            "link": extend_link(arm, 1 + int(np.argmax(lengths[1:])), 0.05),
            "tool": attach_tool(arm, [0.08, 0.0, 0.0]),
            "lock": lock_joint(arm, int(crng.integers(1, arm.n)), 0.0),
        }

        def row(body, cname, K, method, err, model=None):
            med, p90 = pct(err, body.reach)
            rm = getattr(model, "train_rmse", None)
            w.writerow(dict(arm=i, n=arm.n, reach=round(body.reach, 4), change=cname, K_min=K, method=method,
                            median_pct=med, p90_pct=p90, fit_rmse_mm=None if rm is None else round(1000 * rm, 3),
                            lm_iters=getattr(model, "lm_iters", None)))

        tg0 = arm.fk(arm.sample_q(200, np.random.default_rng(4000 + i)))         # pre-change accuracy, own targets
        row(arm, "none", 0, "pre_change_chain", execute(arm, anchored(pre, q0, tg0, old_lo, old_hi), tg0), pre)
        for cname, body in (list(changes.items())[:1] if SMOKE else changes.items()):
            tg = body.fk(body.sample_q(200, np.random.default_rng(4000 + i)))      # = H2
            for K in ([1] if SMOKE else KS):
                qn, xn = babble(body, K, np.random.default_rng(5000 + i + int(K * 100)))   # = H2
                new_lo, new_hi = qn.min(0).values.numpy(), qn.max(0).values.numpy()
                pinned = new_hi - new_lo < PIN
                # the robot's own limits (H2's rule) for models it learned; URDF limits + the same pin rule for the URDF
                lo_ft = np.where(pinned, new_lo, np.minimum(old_lo, new_lo))
                hi_ft = np.where(pinned, new_hi, np.maximum(old_hi, new_hi))
                lo_u, hi_u = np.where(pinned, new_lo, arm.lo), np.where(pinned, new_hi, arm.hi)
                mem = torch.cat([q0.clamp(torch.as_tensor(lo_ft, dtype=torch.float32),
                                          torch.as_tensor(hi_ft, dtype=torch.float32)), qn])
                ft = train_chain_self_model(qn, xn, steps=300, lr=5e-3, seed=i, model=copy.deepcopy(pre).train())
                row(body, cname, K, "chain_ft", execute(body, anchored(ft, mem, tg, lo_ft, hi_ft), tg), ft)
                cc = calibrate(theta_from_chain(pre), qn, xn)
                row(body, cname, K, "calib_chain", execute(body, anchored(cc, mem, tg, lo_ft, hi_ft), tg), cc)
                cu = calibrate(theta_from_arm(arm), qn, xn)
                row(body, cname, K, "calib_urdf", execute(body, anchored(cu, mem, tg, lo_u, hi_u), tg), cu)
                row(body, cname, K, "urdf_pin", execute(body, anchored(arm.fk, mem, tg, lo_u, hi_u), tg))
                f.flush()
        print(f"arm {i} done", flush=True)
    f.close()


if __name__ == "__main__":
    {"h6": run_h6, "h2": run_h2}[SETUP]()
