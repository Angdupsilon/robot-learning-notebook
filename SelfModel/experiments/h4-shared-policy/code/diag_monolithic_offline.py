"""EXPLORATORY (amendment A2): closed-loop probe of the pre-A2 monolithic policy on training arm 300.
Run from SelfModel/ against run.py at commit b78f775f (Monolithic and MONO were removed from run.py in A2)."""
import sys, importlib.util, numpy as np, torch
sys.path.insert(0, "src"); torch.set_num_threads(4)
spec = importlib.util.spec_from_file_location("h4run", "experiments/h4-shared-policy/code/run.py"); R = importlib.util.module_from_spec(spec)
sys.argv = ["x", "0:0"]; spec.loader.exec_module(R)
from task import TaskPolicy, WaypointInterface, feasible_tasks, rollout, GRASP_R
pol = TaskPolicy(); pol.load_state_dict(torch.load(R.POL)); pol.eval()
mono = R.Monolithic(); mono.load_state_dict(torch.load(R.MONO)); mono.eval()
i = 300; arm = R.test_arm(i)
q0, obj, goal = feasible_tasks(arm, R.NT, np.random.default_rng(1 + i))

class Probe:
    def __init__(s, inner): s.inner, s.log = inner, []
    def __call__(s, q, ee, o, g, h):
        dq, c = s.inner(q, ee, o, g, h)
        with torch.no_grad(): d = (arm.fk(q) - torch.where(h[:, None], arm.fk(q), o)).norm(dim=-1)
        s.log.append((d.clone(), c.clone(), h.clone(), dq.abs().max(-1).values.clone())); return dq, c
for name, act in [("expert", WaypointInterface(pol, arm.fk, arm.lo, arm.hi, seed=i)), ("mono", R.mono_actor(mono))]:
    p = Probe(act); ok, err = rollout(arm, p, q0, obj, goal, seed=i)
    D = torch.stack([l[0] for l in p.log]); C = torch.stack([l[1] for l in p.log]); H = torch.stack([l[2] for l in p.log]); M = torch.stack([l[3] for l in p.log])
    print(f"{name}: success {ok.mean():.2f}, median obj-goal {np.median(err)*1000:.0f} mm | episodes ever within grasp radius {(D.min(0).values < GRASP_R).float().mean():.2f}, "
          f"min ee-obj dist median {D.min(0).values.median()*1000:.0f} mm | close rate {C.float().mean():.2f}, ever grasped {H.any(0).float().mean():.2f} | median |dq|max {M.median():.3f}")
# offline: refit-check on this arm's demo data
rec = R.Recorder(WaypointInterface(pol, arm.fk, arm.lo, arm.hi, seed=i))
q0d, objd, goald = feasible_tasks(arm, R.NT, np.random.default_rng(7000 + i)); rollout(arm, rec, q0d, objd, goald, seed=i)
X, Y = torch.cat(rec.X), torch.cat(rec.Y)
with torch.no_grad(): out = mono.net(X)
n = arm.n
dq_rmse = ((out[:, :n] - Y[:, :n]) ** 2).mean().sqrt(); lab = Y[:, 7] > 0.5; pred = out[:, 7] > 0
print(f"offline on arm {i} demos: dq RMSE {dq_rmse:.4f} rad (label |dq| RMS {Y[:, :n].pow(2).mean().sqrt():.4f}), close acc {(pred == lab).float().mean():.3f}, "
      f"recall of close=1 {(pred & lab).sum() / lab.sum():.3f}, label close rate {lab.float().mean():.2f}")
# label consistency: identical inputs with different labels (post-release frozen states)
uniq = torch.unique(X, dim=0).shape[0]; print(f"distinct input rows {uniq} of {len(X)}")
