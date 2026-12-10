# H9 — Is the learned self-model just kinematic calibration?

Requested by the user (2026-12-10) to answer "isn't this just calibration?".

## Question

Classical kinematic calibration starts from the nominal URDF and fits corrections to the DH parameters (plus base and
tool) by nonlinear least squares on measured tool positions. The learned chain self-model fits *the same parameters*
from random restarts, without a URDF. If both land on the same answer, the learned chain *is* calibration, minus the
need for a URDF. What the self-model would add over calibration is then: no URDF, learned joint limits, and the residual
for effects outside the chain class. This experiment measures each of those on the H6 and H2 setups.

## Method

- **Calibration** (`src/calib.py`): Levenberg–Marquardt with Marquardt (diagonal) scaling, float64, forward-mode
  Jacobian. It fits the full parameter set of the chain model: per joint a, α, d and joint offset, plus the tool point
  and the base pose. At most 100 iterations; it stops when the relative cost decrease drops below 1e-9. There is no
  identifiability pruning: the damping holds parameters the data cannot pin down.
  - Starting points: the nominal URDF (`calib_urdf`) or the best restart of the robot's own learned chain
    (`calib_chain`).
  - A check: the nominal parameters reproduce the true FK to 6e-8 m.
- **Same IK for every model in a setup**: anchored gradient IK (8 nearest remembered configs, 100 steps), as the
  learned models in H6 and H2 use. So `nominal_urdf` here differs from H6's row of that name, which used random-restart
  IK.

### Part A — H6 setup (sag and backlash outside the chain class)

20 arms × 4 levels with H6's seeds, bodies, targets and 5-min babbling. True joint limits for all.

| condition | model |
|---|---|
| nominal_urdf | exact geometry, no fit |
| calib_urdf | LM from the exact geometry |
| chain | learned chain, 32 random restarts (= H6) |
| calib_chain | LM polish of the learned chain |
| hybrid | chain + residual MLP (= H6) |
| calib_urdf_residual | calibrated URDF + the same residual MLP |

The nominal URDF is the *exact* geometry, the best case for calibration. A real URDF also has geometric errors.

### Part B — H2 setup (body changes: link +5 cm, tool +8 cm, joint lock)

20 arms × 3 changes × K ∈ {0.1, 0.25, 0.5, 1, 2} min of new babbling, all with H2's seeds. Every fit uses the new
data only.

| condition | model | joint limits |
|---|---|---|
| pre_change_chain | the learned chain on the *original* body (reference accuracy) | babbled |
| chain_ft | H2's fine-tune: 300 Adam steps from the learned pre-change chain | robot's own (H2's rule) |
| calib_chain | LM from the learned pre-change chain | robot's own (H2's rule) |
| calib_urdf | LM from the pre-change URDF | URDF + H2's pin rule |
| urdf_pin | pre-change URDF, not refit | URDF + H2's pin rule |

The IK anchors are the same remembered configs for every condition (old babble clamped to the new limits, plus the
new babble), with positions from each condition's own model.

## Predictions (confirmatory)

1. **(A) Calibration and the learned chain agree.** The per-arm ratio chain / calib_urdf has a median in [0.9, 1.1]
   at every level. Both are the best fit in the same model class; a URDF only gives a better starting point.
2. **(A) The residual, not the URDF, is what beats the chain class.** hybrid < calib_urdf at L2 and L3 on ≥ 15/20
   arms, and hybrid / calib_urdf_residual has a median in [0.9, 1.1] at every level.
3. **(B) The robot's own self-model is as good a starting point for re-calibration as the true pre-change URDF.**
   calib_chain / calib_urdf has a median in [0.8, 1.25] for link, tool and lock at every K ≥ 0.5 min.
4. **(B) A lock needs new limits, not new geometry.** urdf_pin ≤ calib_urdf on ≥ 15/20 arms at every K for the lock.

**Descriptive only (no prediction).** Is H2's 1-minute shortfall a data limit or an optimizer limit? This compares
chain_ft, calib_chain and calib_urdf with pre_change_chain at K = 1 and 2 min. The smoke run below showed one point of
this before the lock, so no confirmatory claim is made.

## Smoke run, seen before this lock (arm 0; it stays in the run)

- Part A, L2: nominal_urdf 1.93, calib_urdf 1.97, chain 1.91, calib_chain 1.96, hybrid 1.46,
  calib_urdf_residual 1.46 (% of reach).
- Part B, link, K = 1: pre_change_chain 0.22, chain_ft 0.36, calib_chain 0.47, calib_urdf 0.43, urdf_pin 10.19.
- The predictions above were drafted before the smoke. The smoke also showed that LM hits its 100-iteration cap. The
  cost keeps falling slowly along poorly identified directions; the fit RMSE is already at the noise floor (3.5 mm for
  2 mm per-axis noise).

## Threats

- Standard DH is singular for parallel consecutive axes (classical work uses modified DH or Hayati parameters). The
  random arms' twists are continuous, so exactly parallel axes do not occur. LM damping keeps steps bounded near them.
- Position-only measurements, for both methods.
- Kinematic simulation; the camera is H1's idealised tracker.

## Run

`code/run.py h6 A:B` and `code/run.py h2 A:B` (arms A..B-1) write `data/h9_calib_{h6,h2}_AA-BB.csv`. On
icic-p7560 (user, 2026-12-10), after H4 and H2b have their workers.
