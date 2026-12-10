# H1 — How much babbling does a self-model need? (protocol, locked before the sweep)

## Question
Given T minutes of random-walk babbling (10 Hz, 2 mm Gaussian position noise), how accurately can a
robot reach held-out targets using a self-model it learned itself, with no URDF?

## Pilot observations that shaped this protocol (exploratory, 3 arms, logged in research-log #3–#5)
- Plain MLP + random-init gradient IK: 26–57% of reach. IK exploits model error off the babbled manifold.
- Seeding IK from the 8 remembered configs nearest the target ("anchored IK"): 2.4–19%, ≈ nearest-neighbour replay.
- Learned kinematic chain (unknown DH, base pose, tool; only prior = n revolute joints in series): 0.07–0.65%.

## Setup
- 20 random arms (seed 0–19), 3–7 revolute joints, reach 0.4–0.9 m (`src/arms.py:random_arm`).
- Budgets T ∈ {0.25, 0.5, 1, 2, 5, 10} min (150 to 6000 samples).
- 200 held-out targets per arm: true FK of uniform joint samples (always reachable).
- Execution clamps commands to the true joint limits.

## Methods
| id | self-model | IK init |
|---|---|---|
| true_fk | the true FK (URDF ceiling) | 8 uniform random restarts, 300 steps |
| chain | learned chain, 32 restarts, 1500 steps | 8 nearest remembered configs, 100 steps |
| mlp_anchor | MLP 3×256 SiLU, 2000 steps | 8 nearest remembered configs, 100 steps |
| mlp_rand | same MLP | 8 uniform random restarts, 300 steps |
| nn_lookup | none — replay nearest remembered config | — |

## Metric
Median (and p90) tool-to-target error as % of arm reach, per arm; report mean over arms ± sem.

## Predictions (confirmatory)
1. chain < 2% of reach by T = 1 min and < 0.5% by T = 5 min on ≥ 18/20 arms.
2. mlp_anchor stays within 1.5× of nn_lookup at every T (network adds little over memory).
3. chain error falls roughly as 1/sqrt(samples) until it hits the noise floor.

## Threats
- Model-class match: sim bodies are exact DH chains; real arms have backlash, flex, calibration offsets. H1 says nothing about them; a later hypothesis must add unmodelled effects.
- Position-only targets; orientation not tested.
- Noise is i.i.d. Gaussian; real visual tracking has bias and occlusion.
