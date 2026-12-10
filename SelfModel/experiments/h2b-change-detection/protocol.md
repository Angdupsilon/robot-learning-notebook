# H2b — Noticing a body change without being told

Queued by the user (2026-12-10). It was first set to wait for H4 and H6; the user then cleared it to start now, on
icic-p7560. The draft (commit e4188cee) was finalised after two smoke runs on arm 0 (listed at the end).

## Question

H2 assumed the robot is told when its body changes. Can it notice by itself, from the gap between what its
self-model predicts and what the camera sees during ordinary work, then re-babble and recover? How fast, how many
false alarms, how small a change can it notice, and how close does it get to being told?

Precedents: Bongard et al. 2006 (re-modelling after losing a limb) and Kwiatkowski & Lipson 2019 (detecting a
deformed part). Both used dedicated exploration and black-box or candidate-model search. Here the detection runs
on task data, with a learned kinematic chain, and the robot's own fit residuals set the threshold.

## Setup (same bodies and changes as H2)

- 20 arms (H1/H2 seeds). Before the change: chain self-model from 5 min of babbling (as H2).
- **Operation stream**: the robot reaches a sequence of random workspace targets with its current self-model
  (anchored IK, then 2 s of joint-space interpolation per reach at 10 Hz). The camera sees the tool at every step
  (2 mm noise). This is task data, not babbling.
- **Change** at a random time, uniform in 60–120 s of operation; the stream runs 121 s past it. Changes:
  - H2's three: link +5 cm, tool +8 cm, joint lock;
  - a magnitude sweep of tool offsets 0.05, 0.1, 0.25, 0.5, 1, 2 and 4 cm.
- **No-change** streams of 1 h per arm (20 h in all) measure false alarms.
- `code/run.py A:B` writes `data/h2b_detect_AA-BB.csv` (one row per stream) and `data/h2b_noalarm_AA-BB.csv`.

## The detector (fixed here)

Body changes show up in two places, so there are two signals:

- **Camera residual (geometry: link, tool).** r_t = observed tool − self-model(measured q_t). The statistic is
  Σ |r|²/σ̂² over a sliding window of 20 steps (2 s). σ̂² is the per-axis residual variance of the robot's own 5-min
  babbling fit (in-sample; ≤ 37 parameters on 3000 samples). Under "no change" the statistic is ~χ²(60). The alarm
  threshold is the χ²(60) quantile for a per-step exceedance probability of 1/36000, i.e. about one per hour at 10 Hz
  (Wilson–Hilferty: 114).
- **Joint tracking (actuation: lock).** A locked joint leaves the self-model correct *at the measured angles* (H2's lock
  pins the encoder at the locked value), so the camera residual stays quiet; the joint just stops following commands.
  The alarm fires when any joint misses its command by > 0.02 rad for 2 s. In the kinematic sim a healthy joint tracks
  exactly inside its limits, so the draft's "5× the babbling-time level" was replaced by a fixed tolerance.

**On an alarm:**

1. Stop the task and babble 15 s from the current pose.
2. **Confirm on the babble data** before touching the model. A change is confirmed if either:
   - Σ |x − model(q)|²/σ̂² over the 150 babble samples exceeds the χ²(450) quantile at p = 1e-4; or
   - a joint's range in the babble data stays below 0.01 rad (H2's lock rule) and it was not already known to be
     pinned.

   Otherwise the alarm is a false alarm and the model is kept. This was added after the first smoke run. In the draft,
   every alarm refit the model on 15 s of new data, and H2 showed a 15-s refit is far worse than the 5-min model, so
   one false alarm would have damaged a good model.
3. If confirmed, refit using H2's fine-tune (300 Adam steps) and H2's joint-limit rule. The refit starts from the model
   the robot had before its first confirmed change and uses *all* re-babble data gathered since. This was fixed after
   the second smoke run: alarms more than 60 s apart had started a new "episode" that refit on 15 s of data alone, and
   the error rose again.
4. Resume the task. After 8 re-babbles (2 min of babbling) the robot keeps its model and the detector is switched off
   for the rest of the stream. σ̂ is not re-estimated.

## Conditions

| id | when the self-model is updated |
|---|---|
| detect | on the detector's confirmed alarms |
| told | at the true change time (forced re-babble and refit, no confirmation step), then by the detector as in detect, so detect vs told isolates the cost of the detection delay |
| never | never (stale self-model) |
| online | no detector, no babbling: every 10 s, 100 fine-tune steps on the last 30 s of operation data, plus H2's lock rule applied to those 30 s |

H2's three changes run all four conditions. The magnitude sweep runs detect and never.

## Metrics

- First confirmed detection: delay in seconds after the change, and which signal fired (camera or tracking).
- Misses: no confirmed alarm within 60 s.
- False alarms per hour on the no-change streams: raw (detector) and confirmed (refits of an unchanged body).
- Median reach error (% of reach) on 200 held-out targets, for the self-model in use 10 s, 30 s, 60 s and 120 s after
  the change. During a re-babble the robot still has its old model.

## Predictions (confirmatory)

1. **Detection.** Link, tool and lock are each detected (confirmed within 60 s) on ≥ 19/20 arms, with a median delay
   ≤ 5 s. Link and tool are first confirmed by the camera residual on ≥ 19/20 arms; the lock by tracking on ≥ 19/20
   arms.
2. **False alarms.** Over the 20 no-change hours: ≤ 1 raw alarm per hour, and ≤ 2 confirmed false alarms in total.
3. **Detecting costs little.** detect is within 1.5× of told at 60 s and at 120 s after the change (median over arms
   of the per-arm ratio, for each of link, tool and lock).
4. **Detection limit.** Tool offsets ≥ 0.5 cm are detected on ≥ 19/20 arms. Every missed change (any magnitude) costs
   < 1% of reach: the never condition's error at 60 s is below 1% wherever detect missed.
5. **Babbling beats passive learning.** online has a higher error than detect at 30 s and at 60 s for link and tool on
   ≥ 15/20 arms.

Descriptive: recovery at 120 s against H2's fine-tune with 2 min of data, and how often the 8-re-babble cap is reached.

## Smoke runs before this lock (arm 0 only; arm 0 stays in the run)

- Smoke 1, draft design: link and tool detected at 0.1 s, lock at 2.0 s. No false alarm in 5 min.
- Smoke 2, with the confirmation step:
  - link detect error: 0.38% at 60 s, then 2.24% at 120 s (the episode reset described above).
  - The 0.1 cm tool offset was not detected; never costs 0.28%.
  - No false alarm in 5 min.
- Smoke 3, final code (single data buffer):
  - link detect error: 0.34% at both 60 and 120 s (told: 0.43 and 0.29);
  - tool: 0.33 / 0.28 (told 0.38 / 0.35);
  - lock: 0.23 / 0.23 (told 0.78 / 0.34);
  - no false alarm in 5 min, and the cap was never reached.

  A short-stream check confirmed the alarm source: the tool change was caught by the camera at 0.1 s and the lock by
  tracking at 2.0 s.
- The predictions were drafted before any smoke run. Prediction 4's sweep was extended down to 0.05 cm after working
  out that χ² detection should reach below 0.5 cm.

## Threats

- A lock that the encoder does *not* see (a slipping coupling: the motor turns, the link does not) would instead show
  up in the camera residual. H2's lock is the encoder-visible kind.
- Kinematic sim; the camera is H1's idealised tracker. A follow-up could reuse H8's SO-100 camera setup.
- One change per stream, so a second change after the first is not tested (the refit pools all data since the first
  confirmed change).
