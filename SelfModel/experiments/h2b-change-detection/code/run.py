"""H2b: noticing a body change without being told (see ../protocol.md).

usage: run.py A:B   (arms A..B-1, the H1/H2 seeds)  ->  data/h2b_detect_AA-BB.csv, data/h2b_noalarm_AA-BB.csv
SMOKE=1 for a quick check (1 arm, short streams).
"""
import copy
import csv
import math
import os
import sys
from pathlib import Path
from statistics import NormalDist

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from arms import (HZ, attach_tool, babble, execute, extend_link, gradient_ik, lock_joint,  # noqa: E402
                  random_arm, train_chain_self_model)

torch.set_num_threads(3)
A, B = (int(v) for v in sys.argv[1].split(":"))
SMOKE = os.environ.get("SMOKE") == "1"
NOISE = 0.002
W = 20                                 # detector window (steps) = 2 s
REACH_STEPS = 20                       # one reach = 2 s of joint-space interpolation
P_FA = 1 / 36000                       # per-step false-alarm probability ~ 1 per hour at 10 Hz
TRACK_TOL, TRACK_STEPS = 0.02, 20      # lock detector: a joint misses its command by > 0.02 rad for 2 s
REBABBLE_MIN = 0.25                    # 15 s per re-babble
MAX_REBABBLES = 8                      # per stream (2 min of babbling), then the detector is switched off
CONFIRM_P = 1e-4                       # confirmation test on the 15 s re-babble
PIN = 1e-2                             # H2: a joint whose range stays below this is locked
ONLINE_EVERY, ONLINE_WINDOW = 10 * HZ, 30 * HZ
CHECKS_S = [10, 30, 60, 120]
SWEEP_CM = [0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0]
NOCHANGE_STEPS = (5 if SMOKE else 60) * 60 * HZ
CONDS = ["detect", "told", "never", "online"]
SUF = "_smoke" if SMOKE else ""


def chi2_upper(k, p):
    """Wilson-Hilferty approximation of the chi-square upper quantile."""
    z = NormalDist().inv_cdf(1 - p)
    return k * (1 - 2 / (9 * k) + z * math.sqrt(2 / (9 * k))) ** 3


THRESH = chi2_upper(3 * W, P_FA)


def anchored(model, q_mem, targets, lo, hi, k=8, steps=100):
    """H2's IK: seeded from remembered configs, their positions re-predicted by `model`."""
    with torch.no_grad():
        x_mem = model(q_mem)
    idx = torch.cdist(targets, x_mem).topk(min(k, len(q_mem)), largest=False).indices
    return gradient_ik(model, lo, hi, targets, init_q=q_mem[idx], steps=steps)


class Robot:
    def __init__(self, model, q_mem, lo, hi, sigma2):
        self.model, self.q_mem, self.lo, self.hi, self.sigma2 = model, q_mem, lo, hi, sigma2

    def clone(self):
        return Robot(copy.deepcopy(self.model), self.q_mem.clone(), self.lo.copy(), self.hi.copy(), self.sigma2)


def evaluate(robot, body, tg):
    q = anchored(robot.model, robot.q_mem, tg, robot.lo, robot.hi)
    return 100 * float(np.median(execute(body, q, tg))) / body.reach


def refit(base, data):
    """H2's fine-tune, from the model before the first confirmed change, on all re-babble data since."""
    Q = torch.cat([d[0] for d in data])
    X = torch.cat([d[1] for d in data])
    ft = train_chain_self_model(Q, X, steps=300, lr=5e-3, seed=0, model=copy.deepcopy(base.model).train())
    new_lo, new_hi = Q.min(0).values.numpy(), Q.max(0).values.numpy()
    pinned = new_hi - new_lo < PIN                     # H2's rule for locked joints
    lo = np.where(pinned, new_lo, np.minimum(base.lo, new_lo))
    hi = np.where(pinned, new_hi, np.maximum(base.hi, new_hi))
    mem = torch.cat([base.q_mem.clamp(torch.as_tensor(lo, dtype=torch.float32),
                                      torch.as_tensor(hi, dtype=torch.float32)), Q])
    return ft, mem, lo, hi, Q, X


def stream(arm, after, t_change, cond, robot0, tg, seed, total_steps):
    """Simulate operation; the body switches from `arm` to `after` at step t_change (None: never).
    Returns detection events and reach errors at the check times."""
    rng = np.random.default_rng(seed)
    g = torch.Generator().manual_seed(seed)
    robot = robot0.clone()
    detector = cond in ("detect", "told")
    q = robot.q_mem[-1:].clone()
    S = dict(t=0, win=[], track=0, rebabble=0, n_babble=0, start=None, data=[], capped=False)
    events = []                                # (step, kind, source): kind rejected | confirmed | forced
    op_q, op_x = [], []
    checks = {s: None for s in CHECKS_S}

    def body_at(tt):
        return after if (t_change is not None and tt >= t_change) else arm

    def record_checks(t_from, t_to):
        if t_change is None:
            return
        for s in CHECKS_S:
            ts = t_change + s * HZ
            if checks[s] is None and t_from <= ts < t_to:
                checks[s] = evaluate(robot, after, tg)

    def alarm(tt, forced=False, source="told"):
        nonlocal q
        body = body_at(tt)
        S["n_babble"] += 1
        qn, xn = babble(body, REBABBLE_MIN, np.random.default_rng(seed * 1000 + S["n_babble"]),
                        q0=q[0].numpy().clip(body.lo, body.hi))
        record_checks(S["t"], S["t"] + len(qn))       # the old model stays in use while babbling
        S["t"] += len(qn)
        S["rebabble"] += len(qn)
        q = qn[-1:].clone()
        S["win"], S["track"] = [], 0
        if not forced:                             # confirm on the babble data before touching the model
            with torch.no_grad():
                stat = float(((xn - robot.model(qn)) ** 2).sum()) / robot.sigma2
            moved = (qn.max(0).values - qn.min(0).values).numpy()
            new_pin = (moved < PIN) & (robot.hi - robot.lo >= PIN)
            if stat <= chi2_upper(3 * len(qn), CONFIRM_P) and not new_pin.any():
                events.append((tt, "rejected", source))
                return
        if S["start"] is None:                     # first confirmed change: remember the model before it
            S["start"] = robot.clone()
        S["data"].append((qn, xn))                 # every refit uses all re-babble data since then
        robot.model, robot.q_mem, robot.lo, robot.hi, _, _ = refit(S["start"], S["data"])
        if len(S["data"]) >= MAX_REBABBLES:        # 2 min of babbling: accept the model, stop re-babbling
            S["capped"] = True
        events.append((tt, "forced" if forced else "confirmed", source))

    forced_done = False
    while S["t"] < total_steps:
        t = S["t"]
        body = body_at(t)
        if cond == "told" and not forced_done and t_change is not None and t >= t_change:
            forced_done = True
            alarm(t, forced=True)
            continue
        target = body.fk(body.sample_q(1, rng))
        q_star = anchored(robot.model, robot.q_mem, target, robot.lo, robot.hi)
        frac = torch.arange(1, REACH_STEPS + 1, dtype=torch.float32)[:, None] / REACH_STEPS
        q_cmd = q + (q_star - q) * frac
        fired = None
        for k in range(REACH_STEPS):
            t = S["t"]
            body = body_at(t)
            qc = q_cmd[k:k + 1]
            qm = torch.minimum(torch.maximum(qc, torch.as_tensor(body.lo, dtype=torch.float32)),
                               torch.as_tensor(body.hi, dtype=torch.float32))
            with torch.no_grad():
                obs = body.fk(qm) + NOISE * torch.randn(1, 3, generator=g)
                r2 = float(((obs - robot.model(qm)) ** 2).sum()) / robot.sigma2
            op_q.append(qm)
            op_x.append(obs)
            q = qm
            record_checks(t, t + 1)
            S["t"] = t = t + 1
            if detector and not S["capped"]:
                S["win"] = (S["win"] + [r2])[-W:]
                S["track"] = S["track"] + 1 if float((qc - qm).abs().max()) > TRACK_TOL else 0
                geo = len(S["win"]) == W and sum(S["win"]) > THRESH
                if geo or S["track"] >= TRACK_STEPS:
                    fired, source = t, ("camera" if geo else "tracking")
                    break
            if cond == "online" and t % ONLINE_EVERY == 0 and len(op_q) >= ONLINE_WINDOW:
                Q = torch.cat(op_q[-ONLINE_WINDOW:])
                X = torch.cat(op_x[-ONLINE_WINDOW:])
                robot.model = train_chain_self_model(Q, X, steps=100, lr=5e-3, seed=0,
                                                     model=copy.deepcopy(robot.model).train())
                moved = (Q.max(0).values - Q.min(0).values).numpy()
                pin = moved < PIN                   # H2's lock rule, on operation data
                robot.lo = np.where(pin, Q.min(0).values.numpy(), robot.lo)
                robot.hi = np.where(pin, Q.max(0).values.numpy(), robot.hi)
                robot.q_mem = torch.cat([robot.q_mem.clamp(torch.as_tensor(robot.lo, dtype=torch.float32),
                                                           torch.as_tensor(robot.hi, dtype=torch.float32)),
                                         Q[::10]])
            if S["t"] >= total_steps:
                break
        if fired is not None:
            alarm(fired, source=source)

    def first(kinds):
        ts = [e[0] for e in events if t_change is not None and e[0] >= t_change and e[1] in kinds]
        return (ts[0] - t_change) / HZ if ts else float("nan")

    post_src = [e[2] for e in events if t_change is not None and e[0] >= t_change and e[1] == "confirmed"]
    pre = [e for e in events if t_change is None or e[0] < t_change]
    post = [e for e in events if t_change is not None and e[0] >= t_change and e[1] != "forced"]
    return dict(first_raw_s=first(("rejected", "confirmed")), first_confirmed_s=first(("confirmed",)),
                n_raw_post=len(post), n_confirmed_post=sum(e[1] != "rejected" for e in post),
                n_raw_pre=len(pre), n_confirmed_pre=sum(e[1] != "rejected" for e in pre),
                rebabble_s=S["rebabble"] / HZ, capped=S["capped"],
                first_source=post_src[0] if post_src else "", **{f"err_{s}s": checks[s] for s in CHECKS_S})


def main():
    out = ROOT / "data" / f"h2b_detect_{A:02d}-{B:02d}{SUF}.csv"
    out_fa = ROOT / "data" / f"h2b_noalarm_{A:02d}-{B:02d}{SUF}.csv"
    fields = ["arm", "n", "reach", "change", "magnitude_cm", "cond", "t_change_s", "first_raw_s", "first_confirmed_s",
              "n_raw_post", "n_confirmed_post", "n_raw_pre", "n_confirmed_pre", "rebabble_s", "capped",
              "first_source"] + [f"err_{s}s" for s in CHECKS_S]
    f, ffa = out.open("w", newline=""), out_fa.open("w", newline="")
    w, wfa = csv.DictWriter(f, fields), csv.DictWriter(ffa, ["arm", "n", "hours", "raw_alarms", "confirmed_alarms",
                                                                         "rebabble_s", "sigma_mm"])
    w.writeheader()
    wfa.writeheader()
    arms = range(A, A + 1) if SMOKE else range(A, B)
    for i in arms:
        arm = random_arm(np.random.default_rng(i), name=f"arm{i}")
        q0, x0 = babble(arm, 5, np.random.default_rng(2000 + i))
        pre = train_chain_self_model(q0, x0, R=32, seed=i)
        with torch.no_grad():
            sigma2 = float(((pre(q0) - x0) ** 2).sum(-1).mean()) / 3     # camera noise, estimated once
        robot0 = Robot(pre, q0, q0.min(0).values.numpy(), q0.max(0).values.numpy(), sigma2)
        crng = np.random.default_rng(3000 + i)
        lengths = np.hypot(arm.a, arm.d)
        changes = [("link", 5.0, extend_link(arm, 1 + int(np.argmax(lengths[1:])), 0.05), CONDS),
                   ("tool", 8.0, attach_tool(arm, [0.08, 0.0, 0.0]), CONDS),
                   ("lock", float("nan"), lock_joint(arm, int(crng.integers(1, arm.n)), 0.0), CONDS)]
        changes += [(f"tool_{cm}", cm, attach_tool(arm, [cm / 100, 0.0, 0.0]), ["detect", "never"])
                    for cm in (SWEEP_CM[1:2] if SMOKE else SWEEP_CM)]
        t_change = int(np.random.default_rng(8000 + i).integers(60 * HZ, 120 * HZ + 1))
        total = t_change + (max(CHECKS_S) + 1) * HZ
        for ci, (name, mag, after, conds) in enumerate(changes):
            tg = after.fk(after.sample_q(200, np.random.default_rng(4000 + i)))
            for cond in (conds[:2] if SMOKE else conds):
                r = stream(arm, after, t_change, cond, robot0, tg, seed=10000 * i + 100 * ci + CONDS.index(cond),
                           total_steps=total)
                w.writerow(dict(arm=i, n=arm.n, reach=round(after.reach, 4), change=name, magnitude_cm=mag,
                                cond=cond, t_change_s=t_change / HZ,
                                **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()
                                   if k in fields}))
                f.flush()
        r = stream(arm, arm, None, "detect", robot0, None, seed=10000 * i + 99, total_steps=NOCHANGE_STEPS)
        wfa.writerow(dict(arm=i, n=arm.n, hours=NOCHANGE_STEPS / HZ / 3600, raw_alarms=r["n_raw_pre"],
                          confirmed_alarms=r["n_confirmed_pre"], rebabble_s=r["rebabble_s"],
                          sigma_mm=round(1000 * math.sqrt(sigma2), 3)))
        ffa.flush()
        print(f"arm {i} done", flush=True)
    f.close()
    ffa.close()


if __name__ == "__main__":
    main()
