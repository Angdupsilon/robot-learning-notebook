# H2 — Does a learned self-model recover when the body changes? (protocol, locked before running)

## Question
After the body changes, how much new babbling does the learned self-model need to beat a controller
that still uses the original (now wrong) description, and to get back to its pre-change accuracy?

## Setup
- Same 20 arms as H1. Before the change, each robot learns a chain self-model from 5 min of babbling.
- Three changes per arm (applied separately):
  - **link**: the longest link among joints 2..n gets +5 cm.
  - **tool**: a tool adds 8 cm along x of the last frame (e.g. a gripper extension or held tool).
  - **lock**: one joint among 2..n (random) locked at 0.
- After the change: K ∈ {0.1, 0.25, 0.5, 1, 2} min of new babbling.
- The robot's joint limits are part of its self-model: learned limits = observed min/max of the joint encoders during babbling (old + new for fine-tuned; new only for scratch).
- 200 held-out targets per arm drawn from the *changed* body's reachable set.

## Methods
| id | model used for IK | limits it believes |
|---|---|---|
| true_new | true FK of the changed body (ceiling) | true |
| stale_urdf | true FK of the original body (a KITE-style decoder that nobody updated) | original |
| stale_chain | learned chain from before the change, not updated | learned before |
| chain_ft | pre-change chain fine-tuned (300 steps) on K min new babbling | learned, old+new |
| chain_scratch | fresh chain trained on K min new babbling only | learned, new |

Anchored IK for learned models: 8 nearest remembered configs; old memories have their positions re-predicted by the updated model.

## Metric
Median tool-to-target error, % of reach; mean over arms. Also K* = smallest K where chain_ft < stale_urdf on ≥ 18/20 arms.

## Predictions (confirmatory)
1. stale_urdf error on link/tool changes ≈ size of the change (≥ 5% of reach for link, ≥ 8% for tool); on lock it is large for most arms.
2. chain_ft beats stale_urdf at K = 0.1 min (6 s, 60 samples) for link and tool changes.
3. chain_ft at K = 1 min is within 2× of its pre-change error for all three changes.
4. chain_ft ≤ chain_scratch at every K (the old self-model is a useful prior), with the gap largest at small K.

## Threats
- Changes stay inside the model class (still a revolute chain); a non-rigid or prismatic change would not.
- Change detection is assumed (we know when to re-babble); detecting it from rising prediction error is a follow-up.
