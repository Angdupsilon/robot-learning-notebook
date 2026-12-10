# H6.1 — Does knowing the approach direction remove H6's backlash floor? (EXPLORATORY)

Follow-up requested by the user (2026-12-10). Exploratory: no confirmatory predictions. Committed before the run.

## Question

In H6 the chain + residual stayed ~1.9× above the oracle at every level. The oracle itself has a floor (1.2% of reach
at L3). H6 executes each target with a random, unknown approach direction per joint, so backlash (±b/2 depending on
the last motion direction) cannot be predicted by any model. The classical fix is *unidirectional positioning*:
always approach the target from the same side. A self-model can then use the direction. Here the residual network
also sees each joint's last motion direction, and the robot approaches every joint from below.

## Setup

H6's arms, seeds, levels, targets and 5-min babbling (20 arms × L0–L3). The direction a babbling sample saw is the
sign of its joint step (as `babble_imperfect` uses).

| condition | approach at execution | model |
|---|---|---|
| oracle, random | random (= H6) | true imperfect FK, no direction |
| oracle_dir, fixed | every joint from below | true imperfect FK with direction +1 |
| hybrid, random | random (= H6) | H6's chain + residual |
| hybrid, fixed | from below | H6's chain + residual (direction-blind) |
| hybrid_dir, fixed | from below | chain + residual that also sees the direction; IK with direction +1 |

`code/run.py A:B` writes `data/h6x_backlash_AA-BB.csv`.

## What to look at

- Does hybrid_dir (fixed) fall below hybrid (random), and how much of the gap to oracle_dir is left?
- Smoke (arm 0, L3, seen before this commit): oracle 1.38, oracle_dir 0.00, hybrid random 3.01, hybrid fixed 3.33,
  hybrid_dir fixed 2.89. A known direction removes all of the oracle's floor, but on this arm the learned residual
  recovers little of it. Most of the hybrid's error at L3 is then sag that the residual does not fit.
