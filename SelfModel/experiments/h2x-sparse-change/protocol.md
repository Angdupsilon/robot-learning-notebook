# H2.1 — Re-fitting after a body change with a sparse-change prior (EXPLORATORY)

Follow-up requested by the user (2026-12-10). Exploratory: no confirmatory predictions. Committed before the run.

## Question

H2's fine-tune refits every parameter on the new data alone. At 1 min it was still 4–6× its pre-change error. A
body change usually touches few parameters (one link, the tool point). An L1 penalty on the change from the robot's
own pre-change parameters should keep the unchanged ones where the old 5-minute babble put them, so the new data only
has to identify what moved.

## Method

Objective: Σ|r|² + N·λ·Σ|θ − θ_pre| over the chain's DH, tool and base parameters (metres and radians). θ_pre is the
best restart of the robot's own pre-change chain. It is solved by Levenberg–Marquardt on an iteratively reweighted
penalty (|δ| ≈ δ²/(|δ_k| + 1e-4)), started from the unpenalised LM fit (H9's `calib_chain`). λ ∈ {1e-5, 1e-4, 1e-3}
per sample.

H2's arms, changes, seeds and K ∈ {0.1, 0.25, 0.5, 1, 2} min. Joint limits and IK anchors as H2's chain_ft.

| condition | fit |
|---|---|
| pre_change_chain | reference: the learned chain on the original body |
| chain_ft | H2's fine-tune (300 Adam steps) |
| lm | unpenalised LM from the pre-change chain (= H9 calib_chain) |
| lm_l1_λ | LM with the L1 change prior |

`n_changed` counts parameters that moved by more than 1e-3. `code/run.py A:B` writes `data/h2x_sparse_AA-BB.csv`.

## What to look at

- Does any λ bring the 1-min error within 2× of pre-change on most arms (H2's P3, which plain fine-tuning failed)?
- How many parameters move per change type? A lock should move ~none.
- Smoke (arm 0, link, K = 1, seen before this commit): pre 0.20, chain_ft 0.37, lm 0.48 (23 moved),
  λ 1e-5 0.52 (11), 1e-4 0.35 (6), 1e-3 0.40 (7).
