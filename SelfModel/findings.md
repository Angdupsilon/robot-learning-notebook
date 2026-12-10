# Research Findings

## Research Question

Can a self-model learned only from a robot's own free exploration (no URDF, no demonstrations) serve as the
interface between a frozen shared policy that outputs task-space intent and a specific body, and recover
when that body changes?

## Current Understanding

*(Outer loop 1, 2026-12-10. Interim: H1 19/20 arms, H2 13/20, H7 14–15/16. H4 and H6 running.)*

**The core claim is about the per-robot module, not the intent format.** Across every experiment so far, the
per-robot piece works only when it has structure. A self-model whose single prior is "n revolute joints in
series" (unknown link geometry, camera-to-base pose and tool point, all fitted) learns from about one minute of
random movement, is correct everywhere in joint space, and re-learns a changed body from seconds of new
movement. Per-robot black-box networks trained on the same data memorise the babbled trajectory: a forward MLP
self-model (H1) and an inverse latent decoder z → joints (H7) fail in the same way, 30–180% error off the
babbled manifold.

This reframes the method as **the robot writing its own URDF**. The learned description inherits what makes a URDF
useful (global correctness, a Jacobian any task-space policy can use, queryable reach and limits) and drops what
makes it brittle: it has to be hand-written, and it goes stale when the body changes.

**The intent format is secondary but not irrelevant.** Explicit xyz cannot express orientation (65% / 32% on a
pose task vs 98% / 88% for pose intent). A latent z from a body-agnostic effect encoder carries pose information
and does not leak body identity (probe 15–26% vs 84–91% on raw effects). It works when decoded through the
structured self-model (95% / 75%), and fails when decoded by a black box (0%). So far a latent adds nothing over
explicit pose intent in this sim. Its possible value is in effects that keypoints don't capture (contact,
deformation), which the sim cannot yet test.

Position vs the closest work: EXSM (Dec 2026) uses a per-robot self-model as the interface to frozen VLAs but
compiles it from the URDF. KITE builds the decoder from the kinematic model. CIALLO fits an opaque embedding and
still needs demos. Our difference, learned from exploration and updating on body change, is exactly what H2 and
H6 measure.

## Key Results

- **H1 (19 arms, interim):** median reach error, % of reach. Learned chain 10.4 / 4.4 / 0.76 / 0.17 / 0.12 /
  0.05 at 15 s / 30 s / 1 / 2 / 5 / 10 min. MLP + anchored IK 29.8 → 3.7, close to nearest-pose replay
  39.9 → 5.3. MLP + random-init IK 47 → 18. Sharp identifiability threshold between 30 and 60 s.
- **H2 (13 arms, interim):** stale URDF 8.8% (link +5 cm), 12.9% (tool +8 cm), 17.1% (locked joint).
  Fine-tuned self-model after 6 s of new babbling: 3.7 / 5.1 / 1.2%; after 1 min 0.33 / 0.39 / 0.21%
  (= pre-change level). From scratch on 6 s: ~42%; it needs ~1 min to match the stale URDF.
- **H7 (14–15 arms, interim):** pose-task success, locked / exploratory: true FK 98/88, explicit pose (chain)
  98/88, latent → chain (exploratory interface) 95/75, explicit xyz 65/32, latent with black-box decoder 0/0
  (20-min decoder 4%). Reach: all explicit 96–100%, latent black-box 4–5%. Leak probe passes.
- **H4 dev:** with a body-agnostic shared policy (chooses waypoint among scene points + open/close), the
  true-URDF pick-and-place ceiling is 87–92% on 5–6 joint arms (a 4-joint arm 57%: script/workspace mismatch).

## Patterns and Insights

- **Black-box per-robot networks memorise; structured ones generalise.** It holds for forward self-models (H1) and
  inverse decoders (H7), at 5 and 20 min of babbling. A structure prior is worth more than 10× more data.
- **Memory helps black boxes but doesn't rescue them.** Seeding IK from remembered poses removes the worst
  failure (47% → 5% at 5 min) but only reaches nearest-neighbour level.
- **The pre-change self-model is a strong prior.** Fine-tuning beats scratch by ~10× at 6–30 s of new data. Body
  change adaptation is fast because most of the body did not change.
- **Body-agnostic effect encoders strip identity.** z is less identifying than the raw effect it is computed from,
  because the bottleneck drops speed/noise statistics that are body-specific.
- **Closed-loop controllers interact with policy discontinuities.** The H4 limit cycle (hover/descend flip) came
  from joint-space interpolation crossing the policy's decision boundary. Cartesian interpolation fixes it.

## Lessons and Constraints

- Never evaluate a learned self-model with random-init IK: it measures off-manifold exploitation, not the model.
- Chain fitting is non-convex: needs ~16–32 parallel restarts; pick the restart with lowest full-data error.
- Babbling speed (≈0.25 rad/s mean) is a hidden confound for "minutes of babbling"; report samples too.
- Orientation from keypoints needs spacing well above noise: 3 cm keypoints with 2 mm noise give a per-step rotation
  signal (1.4 mm) below the noise. Use gripper-sized (~10 cm) spacing.
- BC of a policy with sharp decision boundaries fails as free regression; give it the decision as classification
  (choose among scene points) and distance features.
- IK inside a controller needs: branch consistency (closest-solution tie-break), Cartesian interpolation, and a
  committed global plan when the straight line is blocked.
- Torch threads must be capped (3) per worker; 5 workers on the 10-core M5 saturate it.

## Open Questions

- Model-class mismatch (H6, running): does chain + residual beat the nominal URDF under sag and backlash?
- Does the full pipeline (frozen policy + learned self-model) match the URDF on pick-and-place (H4, running)?
- **Vision (next):** self-observation here is an idealised 3D tracker. Does the chain fit survive keypoints detected
  in rendered images (MuJoCo, SO-100 model)? This is the bridge to the real SO-101 / Franka.
- Babbling budget: can an amortised encoder (babbling context → chain parameters) cut 60 s toward CIALLO's 10 s?
- Capability summary (H5): does reporting learned reach/limits let the policy change strategy?
- Bodies a serial chain cannot express (parallel linkages, soft, mobile bases): where does the structure prior
  break, and is a hybrid (chain + Jacobian-field residual) enough?

## Optimization Trajectory

Proxy: median reach error, % of reach, 5 min babbling. True FK ≈ 0%. MLP + random IK 24.6 → MLP + anchors 5.3 →
learned chain 0.12 (interim, 19 arms).
