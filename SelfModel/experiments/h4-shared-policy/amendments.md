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
