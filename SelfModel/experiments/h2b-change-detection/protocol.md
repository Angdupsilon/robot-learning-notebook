# H2b — Noticing a body change without being told (DRAFT)

**Status: DRAFT, not locked.** Queued by the user (2026-12-10) to start only after H4 and H6 have finished. The
predictions will be finalised and committed before any run.

## Question

H2 assumed the robot is told when its body changes. Can it notice by itself, from the gap between what its
self-model predicts and what the camera sees during ordinary work, then re-babble and recover? How fast, how many
false alarms, and how small a change can it notice?

Precedents: Bongard et al. 2006 (re-modelling after losing a limb) and Kwiatkowski & Lipson 2019 (detecting a
deformed part). Both used dedicated exploration and black-box or candidate-model search. Here the detection runs
on task data, with a learned kinematic chain, and the robot's own fit residuals set the threshold.

## Setup (same bodies and changes as H2)

- 20 arms (H1/H2 seeds). Before the change: chain self-model from 5 min of babbling (as H2).
- **Operation stream**: the robot reaches a sequence of random workspace targets with its current self-model
  (IK, then 2 s of joint-space interpolation per reach at 10 Hz). The camera sees the tool at every step (2 mm noise).
  This is task data, not babbling.
- **Change** at an unknown time (uniform in 60–120 s of operation): link +5 cm, tool +8 cm, joint lock (as H2), and
  a magnitude sweep of tool offsets 0.25, 0.5, 1, 2, 4 cm. **No-change** streams of 1 h per arm measure false alarms.
- **Detector** (fixed before the run): residual r_t = observed tool − self-model(q_t). Statistic = sum of |r|²/σ̂² over
  a sliding window of 20 steps (2 s), where σ̂ is the noise level the robot estimates from held-out residuals of its own
  babbling fit. Under "no change" it is ~χ²(60); alarm when it exceeds the quantile for 1 false alarm per hour of operation.
- **On alarm**: stop the task, babble 15 s, fine-tune the chain as in H2 (300 steps), re-estimate σ̂, resume.

## Conditions

| id | when the self-model is updated |
|---|---|
| detect | on the detector's alarm (ours) |
| told | at the true change time (H2's oracle) |
| never | never (stale self-model) |
| online | no detector, no babbling: fine-tune continuously on the last 30 s of operation data, every 10 s |

## Metrics

Detection delay (s after the change), misses (no alarm within 60 s), false alarms per hour (no-change streams), and
median reach error (% of reach) on 200 held-out targets for the self-model in use 10 s, 30 s, 60 s and 2 min after
the change.

## Predictions (provisional)

1. The three H2 changes are detected within 2 s (median) on ≥ 19/20 arms, with ≤ 1 false alarm per hour.
2. detect is within 1.5× of told at 60 s after the change.
3. A change the detector misses costs < 1% of reach: the detection limit (≈ 3 mm tool offset at 2 mm noise) sits
   near the noise floor, so what is not noticed barely matters.
4. online recovers more slowly than detect and leaves larger errors outside the region the task visits (operation
   data covers less of joint space than babbling).

## Threats

- The joint-lock change keeps reporting the commanded angle on the encoder (as in H2), so only the camera reveals it.
  A real locked joint would also show encoder-vs-command error, which is easier to detect.
- Kinematic sim; the camera is H1's idealised tracker. A follow-up could reuse H8's SO-100 camera setup.
