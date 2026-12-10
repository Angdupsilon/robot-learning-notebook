# H6 — Does the chain prior survive effects a chain cannot express? (protocol, locked before running)

## Question
Real arms sag under gravity and have backlash. A nominal URDF ignores both. A learned chain can absorb part of
them into its parameters; a chain plus a small residual network should absorb most of the smooth part.
Where does each sit relative to the nominal URDF?

## Setup
- Same 20 arms as H1; T = 5 min babbling (3000 samples), 2 mm noise.
- Imperfection levels (sag rad, backlash deg): L0 (0, 0), L1 (0.02, 0.5), L2 (0.05, 1), L3 (0.10, 2).
  Sag: configuration-dependent joint deflection `sag * cos(cumulative angle) * lever`. Backlash: joint lags motor
  by half the dead band against the last motion direction. Execution approach direction is unknown (random).
- 200 held-out targets per arm, generated through the imperfect body (no backlash).

## Methods
| id | model |
|---|---|
| oracle | the true imperfect FK without backlash (best possible without knowing the approach direction) |
| nominal_urdf | the ideal DH chain: what a hand-written URDF would give |
| chain | learned chain (H1 method) |
| hybrid | learned chain + residual MLP (2×128, wd 1e-3, chain frozen) |
| mlp_anchor | MLP + anchored IK |
| nn_lookup | nearest remembered config |

All learned models use anchored IK (8 nearest remembered configs, 100 steps).

## Metric
Median reach error, % of reach, mean over 20 arms, per level.

## Predictions (confirmatory)
1. nominal_urdf error grows with level (≥ 1.5% at L2).
2. hybrid < nominal_urdf at L2 and L3 on ≥ 15/20 arms: a self-model learned from real motion beats an idealised description.
3. hybrid ≤ chain at every level, with the gap growing with level.
4. At L0, hybrid ≈ chain (residual does no harm).

## Threats
- The sag model is smooth and low-dimensional; real flex and cable forces may be harder.
- Backlash is not learnable from static q; its floor (half dead band × lever) is shared by every method.
