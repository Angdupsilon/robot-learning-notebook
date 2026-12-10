"""H8 pilot (EXPLORATORY, before the protocol is locked): chain self-model on the MuJoCo SO-100 from camera
detections, executed under physics. One babbling seed, 2 min, 60 targets."""
import sys, time
import numpy as np
import torch

sys.path.insert(0, "src")
from arms import train_chain_self_model, train_self_model, gradient_ik, nearest_inits  # noqa: E402
from so100 import SO100, babble, sample_targets, execute, to_t                           # noqa: E402

torch.set_num_threads(3)
seed, minutes = int(sys.argv[1]) if len(sys.argv) > 1 else 0, float(sys.argv[2]) if len(sys.argv) > 2 else 2.0
env = SO100(seed=seed)
rng = np.random.default_rng(seed)
t0 = time.time()
Q, D, X = babble(env, minutes, rng)
ok = ~np.isnan(D[:, 0])
print(f"babble {minutes} min: {len(Q)} steps, {ok.sum()} detections, {time.time()-t0:.0f}s", flush=True)
lo, hi = Q.min(0), Q.max(0)                                   # limits the robot has seen itself reach
qT, xT = sample_targets(env, 60, np.random.default_rng(1000 + seed))
targets = to_t(xT)
# reach scale: farthest marker distance from the shoulder (pitch) joint over random poses
env.reset()
sh = env.to_cam(env.d.xanchor[1])
reach = np.linalg.norm(xT - sh, axis=1).max()

obs = {"camera": (Q[ok], D[ok]), "oracle+2mm": (Q, X + 0.002 * rng.standard_normal(X.shape))}
for name, (q, x) in obs.items():
    q_t, x_t = to_t(q), to_t(x)
    t = time.time()
    chain = train_chain_self_model(q_t, x_t, R=32, seed=seed)
    fit_s = time.time() - t
    for model_name, fk in [("chain", chain)] + ([("mlp", train_self_model(q_t, x_t, seed=seed))] if name == "camera" else []):
        init = nearest_inits(q_t, x_t, targets, 8)
        qs = gradient_ik(fk, lo, hi, targets, init_q=init).numpy()
        reached = np.array([execute(env, qq) for qq in qs])
        e = np.linalg.norm(reached - xT, axis=1)
        # also: error the model itself predicts at the achieved command (model error vs execution error)
        print(f"{name:10s} {model_name:5s} fit_rmse {getattr(fk, 'train_rmse', float('nan'))*1000:5.2f} mm  "
              f"reach err median {np.median(e)*1000:5.2f} mm ({100*np.median(e)/reach:.2f}% of {reach:.2f} m)  "
              f"p90 {np.percentile(e,90)*1000:5.1f} mm  fit {fit_s:.0f}s", flush=True)
# true-kinematics ceiling: command the exact joint angles that produced each target
reached = np.array([execute(env, qq) for qq in qT])
e = np.linalg.norm(reached - xT, axis=1)
print(f"true q ceiling: median {np.median(e)*1000:.2f} mm p90 {np.percentile(e,90)*1000:.2f} mm")
