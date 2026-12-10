# H8 — Camera self-observation on a realistic robot model

**Status:** locked before the full run. The pilot (`code/pilot.py`, 1 seed, 60 targets) is EXPLORATORY and
informed the design and the predictions below.

## Question

H1–H7 used procedurally generated DH arms, exact kinematic execution and an idealised 3D tracker. Does the
structured self-model still work when (a) the robot is a real arm model whose joint frames are not in DH form
(SO-100 MJCF), (b) commands are executed by force-limited PD position control under gravity, and (c) the
robot sees itself only through an RGB-D camera, with self-occlusion, pixel quantisation and depth noise?

## Hypothesis

The chain prior ("5 revolute joints in series"; geometry, camera-to-base pose and marker point unknown) fits
camera detections as well as it fits 3D tracker data, because detections are nearly unbiased when the marker is
fully visible. The black-box gap from H1 persists. *Mechanism to test:* camera errors are partly systematic
(configuration-dependent residual occlusion and the sphere-surface depth correction). A parametric model
averages away zero-mean noise but not bias, so with the camera, error should stop improving earlier than with
the tracker.

## Setup

- Robot: `ethz-course-2026/.../so100_pos_ctrl.xml`, 5 arm joints (jaw held closed), MuJoCo position actuators
  (kp 50, ±3.5 N·m), gravity, floor and self-collision, 2 ms physics, 10 Hz control.
- Marker: emissive sphere, r = 1 cm, mounted 3 cm along the gripper frame's +y (`so100.MOUNT`).
- Camera: external, 640×480, fovy 60°, at (0.6, −0.6, 0.55) looking at (0.05, 0, 0.12). Per-pixel depth noise
  σ = 3 mm. Detection: colour threshold; rejected if fewer than 80% of the expected pixel area is visible
  (partial occlusion). Centre = pixel centroid, depth = median depth + 0.707 r, back-projected (OpenCV camera frame).
- Babbling: OU random walk of joint *targets* (same parameters as H1), executed under physics. One 5-min babble
  per seed; budgets use its prefix: 0.5, 1, 2, 5 min. Learner gets measured encoder angles.
- Seeds 0–9.
- Targets: 200 per seed (rng 1000+seed): random q within the true joint limits, marker ≥ 3 cm above the floor,
  no contacts; target = marker centre in the camera frame.
- IK: gradient IK through the self-model inside the joint range seen during babbling (encoder min/max),
  seeded from the 8 remembered configs nearest the target. If the model-predicted residual is > 3 mm,
  escalate: 32 random restarts, 600 steps, keep the better solution.
- Execution: from home (q = 0) under physics, 1 s settle, then 3 encoder-based re-commands (cancel gravity sag).
  Error = true marker centre vs target.
- Reach normalisation: max distance from the shoulder-pitch joint to the marker over 5000 random poses.

## Conditions

| obs | methods |
|---|---|
| camera (detected frames only) | learned chain (R = 32), MLP + anchored IK, nearest-pose replay |
| oracle (true marker centre + 2 mm Gaussian, every frame; the H1 setting) | learned chain |
| ceiling | command the exact joint angles that generated the target |

## Primary metric

Per seed: median reach error (mm and % of reach) over the 200 targets. Also p90, the fraction of targets whose
generating q lies inside the babbled range, and the median over those targets only.

## Predictions (CONFIRMATORY)

1. **Feasibility.** Camera chain at 2 min: median < 1% of reach on ≥ 9/10 seeds.
2. **Structure gap persists.** Camera chain median ≤ 1/5 of camera MLP + anchored IK at every budget ≥ 1 min
   (mean over seeds).
3. **Bias floor.** The camera/oracle chain error ratio (mean over seeds) is larger at 5 min than at 1 min. The
   camera chain stops improving earlier than the tracker-fed one.

## What would change the plan

- P1 fails: the method needs more than a colour marker and depth camera (e.g. multiple markers or views)
  before a real-robot test; investigate which part (occlusion, depth, actuation) dominates.
- P3 fails (no bias floor): detection noise is effectively zero-mean; the camera is not the bottleneck.
