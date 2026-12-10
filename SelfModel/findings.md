# Research Findings

## Research Question

Can a self-model learned only from a robot's own free exploration (no URDF, no demonstrations) serve as the
interface between a frozen shared policy that outputs task-space intent and a specific body, and recover
when that body changes?

## Current Understanding

*(Bootstrap + pilots, 2026-12-10. Sweeps H1 and H2 running.)*

The self-model's **model class** decides everything at small babbling budgets. A black-box MLP fits the
babbled trajectory but is wrong elsewhere in joint space, and gradient IK finds and exploits exactly those
wrong regions. A model whose only prior is "n revolute joints in series" (unknown link geometry, unknown
camera-to-base pose, unknown tool point) is fitted from one minute of babbling to near the sensor-noise floor
and stays correct everywhere, because the structure extrapolates.

That suggests the interface the shared policy needs is not "a learned network per robot" but
"a learned *description* per robot": the URDF becomes something the robot infers about itself rather than
something a human writes. The learned description inherits the URDF's global correctness and keeps the
ability to update when the body changes.

## Key Results

- **Pilot (3 arms, exploratory):** median reach error as % of reach, 5 min babbling:
  MLP + random-init IK 29–41%; MLP + anchored IK 6–7%; nearest-neighbour replay 7–8%; learned chain 0.07–0.09%.
- **H2 smoke test (1 arm):** stale URDF 10–17% after a body change; old self-model fine-tuned on 15 s of new
  babbling 0.6–2.1%; on 1 min 0.4–0.5%. A fresh model on the same 15 s: 10–12%.
- Full H1 (20 arms × 6 budgets) and H2 (20 arms × 3 changes × 5 budgets) pending.

- **H7 smoke test (1 arm):** latent interface 0–1% success vs 99–100% for explicit xyz / pose. The failure is the
  per-robot black-box *inverse* decoder, not the latent: an MLP (pose, desired effect) -> dq fit on 5 min of
  babbling has 180% held-out error even without the encoder and without noise.

## Patterns and Insights

- **Recurring pattern (H1, H7): per-robot black-box networks learned from minutes of babbling memorize instead of
  generalizing.** Forward MLP self-model (H1) and inverse MLP decoder (H7) fail the same way. Whatever the shared
  interface is (xyz, pose, latent), the per-robot side needs structure (a kinematic chain) to work at this budget.
  This makes the structured self-model, not the intent format, the core of the method.

- Memory matters as much as the model: seeding IK from remembered configurations (where the robot has
  actually been) removes most of the black-box failure. The self-model should be "model + episodic memory".
- The pre-change self-model is a strong prior after a change: fine-tuning it beats learning from scratch by
  ~10× at 15 s of new data.

## Lessons and Constraints

- Never evaluate a learned self-model with random-init IK: it measures off-manifold exploitation, not the model.
- Chain fitting is non-convex: needs ~16–32 parallel restarts; pick the restart with lowest full-data error.
- Babbling speed (≈0.25 rad/s mean here) is a hidden confound for "minutes of babbling"; report samples too.
- Workers: torch CPU threads must be capped (3–4) when running sweeps in parallel on the M5.

## Open Questions

- Model-class mismatch: does the chain prior survive backlash, link flex, gravity sag, encoder offsets?
  Likely needs chain + small residual network.
- Plugging into a shared policy (H4): does the frozen task-space policy keep its success rate on unseen arms?
- Capability summary (H5): does reporting reach/limits let the policy change strategy?
- Vision: positions here come from an idealised tracker; real self-observation is a keypoint or mask in an image.
- Is the chain prior too strong for non-arm bodies (soft, parallel, mobile)? That is where Jacobian-field
  style models are needed.

## Optimization Trajectory

Proxy: median reach error, % of reach. Ceiling (true FK) ≈ 0%. Pilot best: learned chain, 0.07% at 5 min.
