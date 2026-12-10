# H7 — Latent interface (protocol, locked before running)

Requested by the user on 2026-12-10.

## Question
Instead of the shared policy emitting explicit task-space intent, it emits a learned latent z. Each robot learns
z -> joint command from its own babbling only (no demos, no URDF). Does a latent interface match the explicit one
on reaching, and beat it on a task explicit xyz cannot express?

## Grounding z without demos (hindsight self-labelling)
1. **Shared effect encoder** E(o_t, o_{t+1}) -> z, z in R^6, with a forward decoder D(o_t, z) -> o_{t+1}
   (latent-action model, cf. LAPA / Genie). Trained once on babbling from 64 random training bodies
   (seeds 200-263, 5 min each). o = tool keypoints only: tool point p0, p1 = p0 + 3 cm along tool x, p2 = p0 +
   3 cm along tool y, plus 2 mm noise. E sees the keypoints relative to p0 and their displacement, never joints
   and never absolute position.
2. **Per-robot decoder** G(q_t, z) -> dq (MLP 3x256). During T = 5 min of babbling the robot applies dq,
   encodes the observed effect z = E(o_t, o_{t+1}) and regresses G(q_t, z) -> dq.
3. **Shared policy** emits z = E(o_t, o_t + desired keypoint motion). In this first stage the policy is a scripted
   task-space servo (desired motion = clip(target keypoints - current, per-step limit)), identical for all
   interfaces, so the comparison isolates the interface.

## Interfaces compared
| id | intent emitted | per-robot module (from 5 min babbling) |
|---|---|---|
| xyz_chain | tool displacement (3) | learned chain, position only (H1 method); DLS on its Jacobian |
| pose_chain | keypoint displacement (9) — CONTROL, richer explicit intent | learned chain predicting the 3 keypoints; DLS on 9-row Jacobian |
| latent | z (6) | G(q, z) inverse decoder |
| true_pose | keypoint displacement (9) | true FK Jacobian (ceiling) |

## Tasks (closed loop, camera sees keypoints, 120 steps)
- **reach**: tool point to a target position; orientation free. Success: < 1 cm.
- **pose**: tool point to target position AND tool x-axis within 15 deg of the target direction. Success: both.
Targets = FK of q_start + U(+-0.5 rad) per joint on the true body (local, always reachable).
Test bodies: 16 unseen arms (seeds 100-115) with 5-7 joints; 100 episodes each.

## Embodiment-leak test
On held-out babbling transitions from 16 training bodies, a probe (MLP, 5-fold) predicts body id from:
(a) z, (b) the raw keypoint effect the encoder sees, (c) joint-space action dq (positive control).
Pass: accuracy(z) <= accuracy(raw effect) + 2 pts, and both far below (c).

## Predictions (confirmatory)
1. reach: xyz_chain >= latent (user's prediction: explicit wins or ties on reaching).
2. pose: latent > xyz_chain by >= 30 pts success (xyz cannot express orientation).
3. pose: pose_chain >= latent (my prediction: the latent's pose win comes from the richer effect space, not from
   latency; a structured forward self-model is more data-efficient than an inverse MLP, cf. H1).
4. leak test passes.

## Threats
- Stage 1 policy is scripted; a learned latent policy may behave differently (stage 2).
- G averages redundant solutions for 7-DoF arms; fine for small steps, may fail for large ones.
- Effects are rigid tool motions only; "push vs touch" (contact) is not yet represented in the sim.
