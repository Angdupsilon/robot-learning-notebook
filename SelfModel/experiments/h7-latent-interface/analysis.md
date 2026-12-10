# H7 analysis — latent interface (final, 16 unseen arms per variant)

Data: `data/h7_locked.csv`, `data/h7_expl.csv`, `results/leak_{locked,expl}.json`. Protocol: c2b8eb75.
Amendments (exploratory): 4e7fd3f2. Figure: `to_human/figs/h7_interfaces.png`.

## Results (mean success over arms)

| Interface | reach (locked / expl) | pose (locked / expl) |
|---|---|---|
| true FK (ceiling) | 99.6 / 95.5 | 98.2 / 88.1 |
| explicit pose · learned chain (control) | 99.6 / 95.5 | 98.4 / 88.1 |
| explicit xyz · learned chain | 99.6 / 95.5 | 64.4 / 32.4 |
| latent · black-box decoder (as specified) | 4.6 / 4.1 | 0.4 / 0.6 |
| latent · 20-min decoder (expl only) | — / 19.2 | — / 4.8 |
| latent → shared decoder → learned chain (EXPLORATORY) | 84.9 / 81.6 | 95.5 / 75.9 |

Leak probe (16-way body ID, chance 6.3%): z 15.3 / 25.7%, raw keypoint effect 84.5 / 91.1%,
joint action 98.2 / 98.2%. Encoder reconstruction error 21 / 23%.

## Predictions (CONFIRMATORY)

1. **Reach: xyz ≥ latent — SUPPORTED** (16/16 arms, both variants; +95 / +91 pts).
2. **Pose: latent > xyz by ≥ 30 pts — REFUTED** for the interface as specified (latent − xyz = −64 / −32 pts;
   the latent fails outright). EXPLORATORY: the structured variant latent → chain beats xyz by +31 / +44 pts on
   16/16 arms, so the prediction holds only if the per-robot decoder is structured.
3. **Pose: explicit pose ≥ latent — SUPPORTED** (16/16 vs the specified latent; 15/16 and 16/16 vs latent → chain).
4. **Leak test passes — SUPPORTED.** z ≤ raw effect + 2 pts by a wide margin (z is *less* identifying than its input).

## Why the specified latent fails

The per-robot black-box decoder G(q, z) → dq cannot be learned from minutes of babbling. Smoke-test diagnosis
(amendments): even with noise-free raw effects and no encoder, the inverse MLP reaches 31% training error and 180%
held-out error at 5 min. With 20 min it improves only to 5% pose / 19% reach. It is the H1 black-box failure,
in the inverse direction.

## Exploratory observations

- **A latent intent cannot say "don't care".** On reach, latent → chain is 15 pts below explicit interfaces: the
  latent must encode a complete tool motion, so it commands a pure translation with orientation fixed, which is
  harder to execute than "move the point, orientation free" (explicit pose uses only the position rows). Explicit
  intent can leave dimensions free; this latent cannot without an extra mask.
- Larger rotations (expl) cost every interface: the true-FK ceiling falls from 98% to 88%, since the local DLS servo
  gets stuck on some ±1 rad targets in 120 steps. Relative order is unchanged.
- xyz falls as joints increase (68 → 57% locked): more joints, more ways to reach a point with the wrong orientation.

## What this rules out / suggests

Rules out per-robot black-box latent decoders at minute-scale babbling. Supports a layered design: a shared,
body-agnostic intent space (explicit pose, or a latent from an effect encoder) decoded by each robot's *structured*
self-model. In this kinematic sim a latent has no advantage over explicit pose. Its possible value is effects
keypoints don't capture (contact, force, deformation), which needs a contact-capable simulator to test.
