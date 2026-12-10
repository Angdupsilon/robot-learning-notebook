# H6 analysis — effects outside the chain model class (final, 20 arms)

Data: `data/h6_mismatch_{00-10,06-10,10-20,16-20}.csv` (480 rows, 24 per arm, no duplicates). Run remotely on
icic-p7560, locked code 9d3c76f3; provenance in `results/REMOTE_RUN.md`.

**Cross-machine check.** At L0 (no imperfection), H6 uses the same arm, babble, target and training seeds as H1's
5-min condition. Its learned chain matches H1's per arm: correlation 0.997, mean 0.117% vs 0.110%, largest per-arm
difference 0.056 points (arm 11, 3 joints). MLP and NN-replay means also match (5.44 vs 5.34, 7.86 vs 7.87). The remote
environment (torch 2.15, numpy 2.2.6) reproduces the Mac's results.

## Results (mean over 20 arms of the per-arm median reach error, % of reach)

| level (sag rad, backlash °) | oracle | nominal URDF | learned chain | chain + residual (hybrid) | MLP anchored | NN replay |
|---|---|---|---|---|---|---|
| L0 (0, 0) | 0.006 | 0.006 | 0.117 | 0.149 | 5.44 | 7.86 |
| L1 (0.02, 0.5) | 0.30 | 0.70 | 0.63 | 0.57 | 5.43 | 7.84 |
| L2 (0.05, 1.0) | 0.59 | 1.69 | 1.45 | 1.18 | 5.59 | 7.94 |
| L3 (0.10, 2.0) | 1.17 | 3.36 | 2.79 | 2.25 | 5.85 | 8.23 |

The oracle knows the sag and backlash model exactly; nominal URDF is the exact geometry without them.

## Predictions (CONFIRMATORY)

1. **Nominal URDF error grows with level, ≥ 1.5% at L2 — SUPPORTED** (0.70 → 1.69 → 3.36%).
2. **Hybrid < nominal URDF at L2 and L3 on ≥ 15/20 arms — SUPPORTED** (19/20 and 20/20; also 19/20 at L1).
3. **Hybrid ≤ chain at every level, gap growing — SUPPORTED for L1–L3, NOT at L0.** 17, 19 and 19/20 arms at L1–L3,
   with the mean gap growing 0.06 → 0.26 → 0.54 points. At L0 the hybrid is worse on 16/20 arms (see 4).
4. **At L0 hybrid ≈ chain (the residual does no harm) — NOT SUPPORTED strictly.** No tolerance was locked. The
   residual adds a small error when there is nothing to model: +0.03 points mean (0.149 vs 0.117%), at most
   +0.10 points; worse on 16/20 arms. In absolute terms that is ~0.15 mm on a 0.5 m arm.

## What it means

- A self-model learned from the robot's own motion beats a perfect-geometry URDF once the body has effects the URDF
  leaves out: −30% error at L2, −33% at L3. Even the plain chain beats it on 18–19/20 arms at L2–L3, because a fitted
  geometry absorbs the average sag into slightly different link parameters. The residual network takes the
  configuration-dependent part.
- **Backlash sets the floor.** The hybrid stays ~1.9× above the oracle at every level. Its input is joint angles
  only, so it cannot represent direction-dependent backlash. Adding the last motion direction to the residual's
  input is the obvious next step.
- **Medians improve, tails do not (EXPLORATORY).** At L1–L2 the learned models' p90 is worse than the URDF's (2.6 vs
  1.4% at L1). These are the chain-fit tails already seen in H1 (p90 1.9% at 5 min). At L3 the hybrid also wins the
  tail (5.9 vs 6.3%).
- The black-box MLP stays at ~5.5% at every level; it is limited by memorisation, not by the imperfections.
