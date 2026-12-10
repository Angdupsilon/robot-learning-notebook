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

## Main Limitation

**H4 tests the interface, not whether a real VLA's output transfers.** The H4 policy is scripted (BC of a
scripted expert on free-floating tool states) and body-agnostic by construction, so it never faces what a
real VLA would:
- a **visual embodiment gap**: a VLA sees the robot's own body in its images, and a different arm changes its input;
- **controller-coupled intent**: a VLA's actions are learned together with the controller of the robots it was
  trained on, so its "task-space intent" may not mean the same thing through a different interface;
- **infeasible commands**: a VLA can ask for motions a given body cannot make.

Positive H4 results therefore show that a learned self-model can stand in for the URDF under a task-space
policy, not that existing VLA outputs can be routed through it. The real-VLA test is planned separately by the
user; this project does not start it.

## Key Results

- **H1 (19 arms, interim):** median reach error, % of reach. Learned chain 10.4 / 4.4 / 0.76 / 0.17 / 0.12 /
  0.05 at 15 s / 30 s / 1 / 2 / 5 / 10 min. MLP + anchored IK 29.8 → 3.7, close to nearest-pose replay
  39.9 → 5.3. MLP + random-init IK 47 → 18. Sharp identifiability threshold between 30 and 60 s.
- **H2 (final, 20 arms):** stale URDF 8.6% (link +5 cm), 12.5% (tool +8 cm), 18.0% (locked joint). The fine-tuned
  self-model beats it after 6 s of new babbling on 20/20 arms for every change (4.0 / 4.5 / 1.2%). After 1 min it is
  at 0.32 / 0.36 / 0.22%, which is still 4–6× its pre-change error (0.11%; within 2× on only 4/20 arms, P3 refuted).
  It reaches pre-change level only at ~2 min. From scratch on 6 s: ~42%, ~1 min to match the stale URDF; by 2 min
  scratch matches fine-tuning on about half the arms.
- **H7 (14–15 arms, interim):** pose-task success, locked / exploratory: true FK 98/88, explicit pose (chain)
  98/88, latent → chain (exploratory interface) 95/75, explicit xyz 65/32, latent with black-box decoder 0/0
  (20-min decoder 4%). Reach: all explicit 96–100%, latent black-box 4–5%. Leak probe passes.
- **H6 (final, 20 arms):** with gravity sag and backlash the URDF omits, the learned chain + small residual beats the
  perfect-geometry URDF on 19/20 arms at L2 and 20/20 at L3 (1.18 vs 1.69%, 2.25 vs 3.36%). It stays ~1.9× above an
  oracle that knows the imperfections: backlash is direction-dependent and the residual sees only joint angles. At
  L0 the residual costs +0.03 points.
- **H4 dev:** with a body-agnostic shared policy (chooses waypoint among scene points + open/close), the
  true-URDF pick-and-place ceiling is 87–92% on 5–6 joint arms (a 4-joint arm 57%: script/workspace mismatch).

## Patterns and Insights

- **Black-box per-robot networks memorise; structured ones generalise.** It holds for forward self-models (H1) and
  inverse decoders (H7), at 5 and 20 min of babbling. A structure prior is worth more than 10× more data.
- **Memory helps black boxes but doesn't rescue them.** Seeding IK from remembered poses removes the worst
  failure (47% → 5% at 5 min) but only reaches nearest-neighbour level.
- **The pre-change self-model is a strong prior, but plain fine-tuning wastes it.** Fine-tuning beats scratch by
  10–35× at 6–30 s of new data, yet at 1 min it is still 4–6× worse than before the change. Refitting every
  parameter on new data alone discards what the old data pinned down about the parts that did not change. Next
  test: penalise parameter change (sparse-change prior), and fine-tune longer.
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

- Backlash: add the last motion direction to the residual's input (H6 floor is ~1.9× oracle).
- Does the full pipeline (frozen policy + learned self-model) match the URDF on pick-and-place (H4, running)?
- **Vision (H8, running):** does the chain fit survive a real arm model (MuJoCo SO-100, PD control under gravity)
  seen only through an RGB-D camera? Pilot: 1.26 mm (0.32% of reach) vs MLP 18 mm. Bridge to the real SO-101 / Franka.
- **Queued after H4 and H6 (user designs):** H5, a two-way interface where the self-model reports reach, height
  range and learned joint limits, and a policy trained on random capability vectors re-plans for weaker arms;
  H2b, automatic change detection from prediction-vs-camera error, then re-babbling.
- Babbling budget: can an amortised encoder (babbling context → chain parameters) cut 60 s toward CIALLO's 10 s?
- Bodies a serial chain cannot express (parallel linkages, soft, mobile bases): where does the structure prior
  break, and is a hybrid (chain + Jacobian-field residual) enough?

## Optimization Trajectory

Proxy: median reach error, % of reach, 5 min babbling. True FK ≈ 0%. MLP + random IK 24.6 → MLP + anchors 5.3 →
learned chain 0.12 (interim, 19 arms).
