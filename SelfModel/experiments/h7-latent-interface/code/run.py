"""H7 sweep. usage: run.py VARIANT  where VARIANT in {locked, expl}.

locked: protocol as written (keypoints 3 cm, pose-target spread 0.5 rad).
expl  : EXPLORATORY, added after the smoke test: keypoints 10 cm (gripper-sized, rotation observable above noise),
        spread 1.0 rad (targets need real reorientation), plus a decoder trained on 20 min of babbling.
Both add the exploratory interface latent_sm (z -> shared decoder -> effect -> learned pose chain)."""
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
import pose  # noqa: E402
from arms import feat, random_arm, train_chain_self_model  # noqa: E402

torch.set_num_threads(3)
VAR = sys.argv[1]
KP, SPREAD = {"locked": (0.03, 0.5), "expl": (0.10, 1.0)}[VAR]
pose.set_kp_len(KP)
OUT = ROOT / "data" / f"h7_{VAR}.csv"
RES = ROOT / "experiments" / "h7-latent-interface" / "results"
FIELDS = ["variant", "arm", "n", "task", "interface", "babble_min", "success", "pos_mm_med", "ang_deg_med"]

# ---------------- shared effect encoder on 64 training bodies
t0 = time.time()
A, B, per_body = [], [], []
for s in range(200, 264):
    b = random_arm(np.random.default_rng(s))
    q, kp = pose.babble_kp(b, 5, np.random.default_rng(s))
    A.append(kp[:-1]); B.append(kp[1:])
lam = pose.train_lam(torch.cat(A), torch.cat(B), steps=6000, seed=0)
torch.save(lam.state_dict(), ROOT / "data" / f"h7_lam_{VAR}.pt")
with torch.no_grad():
    kt, kn = torch.cat(A)[:20000], torch.cat(B)[:20000]
    d = kn - kt
    recon = ((lam.decode(kt, lam.encode(kt, d)) - d).norm(dim=(-1, -2)) / d.norm(dim=(-1, -2))).median().item()
print(f"LAM trained {time.time() - t0:.0f}s, recon rel err {recon:.3f}", flush=True)

# ---------------- embodiment-leak probe (16 training bodies, fresh babbling)
def probe(X, y, steps=2000, seed=0):
    torch.manual_seed(seed)
    perm = torch.randperm(len(y))
    X, y = X[perm], y[perm]
    k = int(0.8 * len(y))
    mu, sd = X[:k].mean(0), X[:k].std(0) + 1e-6
    X = (X - mu) / sd
    net = nn.Sequential(nn.Linear(X.shape[1], 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 16))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    for _ in range(steps):
        i = torch.randint(0, k, (512,))
        loss = nn.functional.cross_entropy(net(X[i]), y[i])
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        return (net(X[k:]).argmax(-1) == y[k:]).float().mean().item()

Z, RAW, JS, Y = [], [], [], []
for j, s in enumerate(range(200, 216)):
    b = random_arm(np.random.default_rng(s))
    q, kp = pose.babble_kp(b, 1, np.random.default_rng(10_000 + s))
    with torch.no_grad():
        Z.append(lam.encode(kp[:-1], kp[1:] - kp[:-1]))
    RAW.append(torch.cat([pose.rel(kp[:-1]), (kp[1:] - kp[:-1]).reshape(-1, 9)], -1))
    pad = lambda v: torch.cat([v, torch.zeros(v.shape[0], 7 - v.shape[1])], -1)
    JS.append(torch.cat([pad(q[:-1]), pad(q[1:] - q[:-1])], -1))
    Y.append(torch.full((q.shape[0] - 1,), j))
Y = torch.cat(Y)
leak = {"z": probe(torch.cat(Z), Y), "raw_effect": probe(torch.cat(RAW), Y), "joint_action": probe(torch.cat(JS), Y),
        "chance": 1 / 16, "lam_recon_rel_err": recon, "variant": VAR}
json.dump(leak, open(RES / f"leak_{VAR}.json", "w"), indent=1)
print("leak probe", leak, flush=True)

# ---------------- per-robot modules and servo tests on 16 unseen arms
f = OUT.open("w", newline="")
w = csv.DictWriter(f, FIELDS)
w.writeheader()
for i in range(100, 116):
    rng = np.random.default_rng(i)
    arm = random_arm(rng, n=int(rng.integers(5, 8)), name=f"arm{i}")
    q, kp = pose.babble_kp(arm, 5, np.random.default_rng(2000 + i))
    chain = train_chain_self_model(q, kp[:, 0], R=32, seed=i)
    pc = pose.train_pose_chain(q, kp, R=32, seed=i)
    G = pose.train_decoder(lam, q, kp, seed=i)
    ifaces = {
        "true_pose": dict(model=lambda qq, a=arm: pose.true_kp(a, qq)),
        "xyz_chain": dict(model=chain),
        "pose_chain": dict(model=pc),
        "latent": dict(lam=lam, G=G),
        "latent_sm": dict(lam=lam, model=pc),
    }
    babble_min = {k: 5 for k in ifaces}
    if VAR == "expl":
        q20, kp20 = pose.babble_kp(arm, 20, np.random.default_rng(3000 + i))
        ifaces["latent_20min"] = dict(lam=lam, G=pose.train_decoder(lam, q20, kp20, seed=i))
        babble_min["latent_20min"] = 20
    q0, kt = pose.local_targets(arm, 100, np.random.default_rng(4000 + i), spread=SPREAD)
    for task in ["reach", "pose"]:
        for name, kw in ifaces.items():
            kind = "latent" if name == "latent_20min" else name
            ok, pos, ang = pose.servo(arm, pose.make_actor(kind, **kw), q0, kt, task, seed=i)
            w.writerow(dict(variant=VAR, arm=i, n=arm.n, task=task, interface=name, babble_min=babble_min[name],
                            success=round(float(ok.mean()), 3), pos_mm_med=round(1000 * float(np.median(pos)), 2),
                            ang_deg_med=round(float(np.median(ang)), 2)))
    f.flush()
    print(f"arm {i} done", flush=True)
f.close()
