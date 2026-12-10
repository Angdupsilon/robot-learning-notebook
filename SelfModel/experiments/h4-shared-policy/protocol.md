# H4 — A frozen task-space policy on unseen bodies through a learned self-model (protocol, locked before running)

## Question
One shared policy, trained without any robot body, outputs task-space intent. Each unseen robot plugs in only its
own self-model learned from babbling. Does pick-and-place success match the URDF ceiling? How does that compare with
today's design, a single policy whose head outputs joint actions directly?

## Pre-lock development (exploratory, logged #10, #13-#15)
Controller fixes found on arms 100-102 with the expert through the true FK: IK branch flipping (closest-solution
tie-break), a hover/descend limit cycle (2 cm Cartesian interpolation), blocked straight lines (committed global IK
plan). The ceiling went from 30-75% to 87-92% on 5-6 joint arms; a 4-joint arm stays at ~57% because the
"hover then descend vertically" script often does not fit its workspace, so H4 uses 5-7 joint arms only. The BC
policy failed with free waypoint regression (0%) and was restructured to choose its waypoint among scene points
(hover above / at the object or goal) + open/close; it now reproduces the expert (99.9% exact waypoints, 87-92%).

## Setup
- **Shared policy**: `TaskPolicy` (src/task.py), BC from the scripted expert on free-floating tool states,
  3000 steps, seed 0. Frozen. Inputs: tool position, object and goal relative to tool, distances, holding flag.
- **World**: kinematic; grasp within 1.2 cm attaches the object to the true tool point; success = released within
  1.5 cm of the goal; 150 steps; camera sees tool and object with 2 mm noise.
- **Test bodies**: seeds 100-115, 5-7 joints (`random_arm(rng, n=rng.integers(5, 8))`, as in H7). 40 tasks per arm,
  object/goal waypoints all reachable by the true body.
- **Interface**: `WaypointInterface` (Cartesian 2 cm steps, IK on the self-model, committed global plan on
  blocked lines). Learned models get babbling memory as IK anchors.

## Conditions
| id | per-robot part | notes |
|---|---|---|
| true_fk | true FK (URDF) | ceiling |
| chain_5min | learned chain, 5 min babbling | ours |
| chain_1min | learned chain, 1 min | ours, low budget |
| mlp_5min | MLP self-model, 5 min | black-box self-model |
| monolithic | none: joint-space BC policy (outputs dq padded to 7 + close) trained on expert rollouts of 16 training arms (seeds 300-315, 5-7 joints, 40 tasks each, true-FK interface) | today's design, zero-shot on unseen arms |
| monolithic_train | the same policy on its own training arms 300-303 | sanity check that it learned |
| tool:true_new | true FK of the changed body (tool +8 cm along last-frame x) | ceiling after change |
| tool:stale_urdf | original FK | URDF nobody updated |
| tool:stale_urdf_bc | original FK + camera bias correction | strongest no-learning fix |
| tool:chain_ft | chain_5min fine-tuned on 15 s of babbling after the change | ours |

## Metric
Success rate per arm; mean over arms; also success relative to the arm's true-FK ceiling.

## Predictions (confirmatory)
1. chain_5min reaches >= 0.95 of the true_fk success (mean over arms); chain_1min >= 0.85.
2. mlp_5min <= 0.5 of true_fk.
3. monolithic <= 20% on unseen arms, while monolithic_train >= 60% (the failure is transfer, not learning).
4. Tool change: stale_urdf <= 30%; stale_urdf_bc partially recovers (between stale_urdf and chain_ft);
   chain_ft >= 0.9 of tool:true_new.

## Threats
- Scripted-expert BC policy, not a VLA: the policy is trivially body-agnostic by construction; H4 tests the
  interface, not policy learning.
- Kinematic world, no contact dynamics; grasp is a radius test.
- The monolithic baseline gets no body description; a GET-Zero-style body-conditioned joint policy would be stronger.
