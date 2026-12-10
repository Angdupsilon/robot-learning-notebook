# H1 analysis — babbling budget × self-model family (final, 20 arms)

Data: `data/h1_budget.csv` (500 rows, no duplicates). Protocol: commit a272e492. Figure: `to_human/figs/h1_budget.png`.

## Results (mean over 20 arms of the per-arm median reach error, % of reach)

| Babbling | samples | learned chain | MLP + anchored IK | NN replay | MLP + random-init IK |
|---|---|---|---|---|---|
| 15 s | 150 | 10.51 | 29.80 | 39.56 | 47.23 |
| 30 s | 300 | 4.36 | 21.21 | 29.57 | 45.96 |
| 1 min | 600 | 0.75 | 14.49 | 19.71 | 36.15 |
| 2 min | 1200 | 0.16 | 9.40 | 13.59 | 32.19 |
| 5 min | 3000 | 0.11 | 5.34 | 7.87 | 24.03 |
| 10 min | 6000 | 0.05 | 3.75 | 5.37 | 18.09 |

True FK (URDF ceiling): 0.01%. Chain p90: 6.9% at 1 min, 1.9% at 5 min, 0.8% at 10 min.

## Predictions (CONFIRMATORY)

1. **Chain < 2% at 1 min and < 0.5% at 5 min on ≥ 18/20 arms — SUPPORTED.** 20/20 and 20/20.
   Worst arms: 1.84% at 1 min (arm 10), 0.47% at 5 min (arm 9).
2. **MLP-anchored within 1.5× of NN replay at every budget — SUPPORTED.** Per-arm ratio ≤ 1.34 everywhere;
   mean ratio 0.70–0.78. The MLP is ~25% better than pure replay but nowhere near the chain.
3. **Chain error ∝ 1/√samples until the noise floor — REFUTED.** The log-log slope is −2.1 from 15 s to 2 min
   and −1.1 from 1 to 10 min, far steeper than −0.5. The early drop is an *identifiability transition*:
   below ~300 samples the chain's parameters are not pinned down (some restarts fit the data with the wrong
   geometry); above ~600 they are, and error then falls with both more averaging and wider coverage of the
   correlated random walk. Median error at 10 min (0.05%) is ~8× *below* the per-sample noise (2 mm ≈ 0.4% of
   reach), as expected for a parametric model that averages noise across thousands of samples.

## Exploratory observations

- Tails matter for grasping: at 1 min the median is 0.75% but p90 is 6.9%, so 10% of targets miss by ~3 cm on
  a 0.5 m arm. 2 min is the practical budget for manipulation (median 0.16%, p90 4.4%).
- Mean chain fit time: 26 s on 4 CPU threads (32 restarts × 1500 steps).
- MLP with random-init IK never gets below 18%. It is the failure mode a naive "learn a forward model and invert
  it" approach hits.

## What this rules out / suggests

Rules out a black-box per-robot self-model at minute-scale budgets. Suggests the method's babbling budget is set
by identifiability (~1–2 min for 3–7 joint arms), and that an amortised estimator (H3) could reach the
identifiable regime sooner by starting from a good parameter guess rather than 32 random restarts.
