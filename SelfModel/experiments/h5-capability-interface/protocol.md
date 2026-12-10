# H5 — Two-way interface: the self-model tells the policy what the body can do (DRAFT)

**Status: DRAFT, not locked.** User design (2026-12-10), queued to start only after H4 and H6 have finished. Read
RAM (arXiv 2606.09108) before locking.

## Question

So far the interface is one-way: the policy says where the tool should go and the self-model makes it happen. A
weaker arm cannot reach every goal. If the self-model also reports a capability vector, can a policy that never saw
a body, trained on random capability vectors, re-plan for weaker arms? Compare no, learned and true capabilities on
tasks with out-of-reach goals.

## Design decision: what the capability vector is

A policy trained with random capability vectors and no body can only use terms that define a feasible region by
themselves. Raw joint limits do not: without the body they say nothing about where the tool can go. So the self-model
turns its learned chain **and its learned joint limits** into a workspace summary, which is what the policy sees:

c = (shoulder position, R_min, R_max, z_min, z_max, φ_min, φ_max)

- shoulder position: the first joint's location in the camera frame (from the learned chain);
- R_min, R_max: radial distance range of the tool from the shoulder;
- z_min, z_max: height range; φ_min, φ_max: azimuth range (set mainly by the base joint's limits).

Computed by sampling the self-model inside its learned joint limits (true FK and true limits for "true capability").
Feasible region for the policy = shell × height band × azimuth wedge. This is a lossy summary of the true reachable
set; how lossy is itself measured (prediction 3).

## Setup

- **Policy**: TaskPolicy (as H4) plus c as input. Trained by BC with no body: random c, random object and goal. A
  scripted expert places the object at the goal if the goal (and the point above it) lies in the region c describes,
  otherwise at the closest such point. Frozen afterwards.
- **Bodies**: 16 unseen random 5–7 joint arms (new seeds), plus "weaker" variants of each: links scaled ×0.7 and
  joint ranges shrunk to 60%.
- **Tasks**: 40 per body, object always reachable; goal out of reach for half of them (beyond the true reachable set,
  checked by dense sampling of true FK).
- **Interface**: H4's WaypointInterface with the learned chain (5 min babbling) for every condition, so only the
  capability input differs.

## Conditions

| id | capability given to the policy |
|---|---|
| none | H4's policy, no capability (tries to go to the goal) |
| learned | c from the learned chain + babbled joint limits (ours) |
| true | c from true FK + true joint limits |
| oracle | expert places at the true reachable point closest to the goal (dense true-FK sampling): best achievable |

## Metrics

Final object-to-goal distance minus the oracle's (excess distance), on out-of-reach and in-reach goals separately.
Also success (object released within 1.5 cm of the oracle placement) and failures to release.

## Predictions (provisional)

1. Out-of-reach goals: none leaves the object ≥ 5 cm farther from the goal than learned (mean excess distance).
2. In-reach goals: learned costs ≤ 5 pts success relative to none.
3. learned is within 1 cm of true; the gap from true to oracle (summary loss) is larger than from learned to true
   (self-model error).

## Threats

- The workspace summary is a hand-designed shape; a learned reachability embedding (RAM-style, but fitted from the
  self-model rather than the URDF) would be the stronger version.
- Placing "as close as possible" is one re-planning behaviour; others (handover, repositioning the base, refusing) are
  out of scope.
