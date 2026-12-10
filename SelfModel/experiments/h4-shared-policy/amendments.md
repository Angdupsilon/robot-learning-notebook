# H4 protocol amendments

## A1 — fair ceiling and low-ceiling arms (2026-12-10, before any learned-condition result was inspected)

Raised by the user from the partial run (`data/h4_shared_policy_*.csv`, first arms). The partial run is discarded;
H4 is re-run from scratch with the amended code. The learned conditions' code is unchanged.

**1. Equal IK anchors for every condition.** In the locked code, the learned conditions got babbling memory as IK
anchors and the reference conditions did not, so a learned model could beat the "ceiling" (user: chain_1min
97.5% vs true_fk 87.5% on arm 100). From now on every WaypointInterface condition gets the same remembered joint
configurations as the learned condition it is compared with, with positions from *its own* model:

| condition | q_mem | x_mem |
|---|---|---|
| true_fk | q5 (the 5-min babble used by chain_5min / mlp_5min) | true FK(q5) |
| chain_5min, chain_1min, mlp_5min | unchanged (babbled q, observed positions) | unchanged |
| tool:true_new | q5 ∪ qn (as tool:chain_ft) | changed-body FK |
| tool:stale_urdf, tool:stale_urdf_bc | q5 ∪ qn | original FK |
| tool:chain_ft | unchanged (q5 ∪ qn, fine-tuned model's positions) | unchanged |

Reference conditions keep the true joint limits; learned conditions keep the babbled range.

**2. Low-ceiling arms.** The scripted "hover, then descend vertically" task does not fit every random workspace
(user: arm 108 true_fk 15%). That is a property of the task script, not of any self-model. Rule, fixed now:

- An arm is **in scope** if its amended true_fk success is ≥ 50%. For the tool-change block the same rule applies
  to tool:true_new, separately.
- The predictions and headline means are computed over in-scope arms only. Success relative to the ceiling is
  computed only for in-scope arms.
- Out-of-scope arms are not dropped silently: they are listed, flagged, and shown with every condition in a full
  per-arm table.
- If fewer than 10 of the 16 arms are in scope, the result is reported as limited by the task script, and no arms are
  added or replaced.

The monolithic baseline is handled in A2.

## A2 — the monolithic baseline is reported as not working (2026-12-10, before the re-run)

Raised by the user from the partial run: `monolithic_train` was 0% on its own training arms, while prediction 3 requires
≥ 60% ("the failure is transfer, not learning"). The user's instruction: diagnose and fix, or report it as not working,
and never claim "monolithic fails to transfer".

**Diagnosis** (exploratory; `code/diag_monolithic_offline.py`, `code/diag_monolithic.py`,
output in `results/monolithic_diagnosis.txt`; training arms 300–315 only, no test arm was touched):

- The expert is fine: on arm 300 the true-FK interface succeeds on 90% of tasks.
- The gripper is not the problem: offline close/open accuracy is 1.00.
- The action scale is not the problem: labels have RMS 0.065 rad/step, well inside the ±0.15 clamp.
- Offline fit is poor: dq RMSE 0.031 rad vs label RMS 0.065 on the training data itself. In closed loop the arm never
  comes within the grasp radius (median closest approach 148 mm), so the object never moves.
- Four retrained variants all get **0% on their own training arms**:
  V0 the original data (all 150 steps, 16 arms); V1 only steps before release (the recorder had also logged ~2/3
  frozen post-release steps); V2 active steps of a **single arm**, tested on that arm; V3 active steps, 16 arms, plus
  a body description (DH parameters, joint limits, tool), GET-Zero style.

V2 rules out body averaging and padding, V1 rules out the recording issue, V3 rules out missing body identity. What
remains is that per-step joint-space behaviour cloning of this expert does not work at this scale. A likely reason (not
tested): the expert's joint actions come from IK on a committed plan, so the same state can map to different joint
motions (IK branches, plan history), and an MSE regressor averages them.

**Decision.**

- The monolithic baseline is reported as **not working**. Prediction 3 is **not tested**: no statement about how a
  monolithic policy transfers is made from H4.
- The `monolithic` and `monolithic_train` conditions are removed from the re-run. The removed code is in commit
  b78f775f (`run.py`).
- A stronger joint-space baseline (DAgger, action chunking, a diffusion policy) is out of scope here. It goes in Open
  Questions.

**Re-run** (amendments A1 + A2 together): test arms 100–115, split `0:4`, `4:8` (Mac) and `8:12`, `12:16`
(icic-p7560). Every worker uses the committed task-policy checkpoint `data/h4_task_policy.pt`
(sha256 4566a8c6…b96e, trained by `run.py prep` before A1; A1 and A2 do not touch the policy), so `prep` is not re-run.
