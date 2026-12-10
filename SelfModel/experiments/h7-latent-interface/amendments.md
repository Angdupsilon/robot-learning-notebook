# H7 amendments (added after the 1-arm smoke test, before any sweep result). All EXPLORATORY.

Smoke test (arm 100, 8-body encoder, discarded): explicit interfaces 99-100% on reach, latent 0-1%.
Diagnosis: (1) with 3 cm keypoints the per-step rotation signal (1.4 mm) is below the 2 mm noise;
(2) the black-box inverse decoder G(q, effect) -> dq overfits 5 min of babbling even with noise-free raw effects
(31% train / 180% held-out dq error), so it is not a problem of the latent itself. And with spread 0.5 rad the
pose task needs little reorientation (xyz already 64%).

Added, without changing the locked run:
- variant `expl`: keypoints 10 cm (gripper-sized), pose-target spread 1.0 rad, and `latent_20min` (decoder on 20 min).
- interface `latent_sm` in both variants: z -> shared forward decoder D -> predicted keypoint effect -> DLS on the
  robot's learned pose chain. Tests whether a latent works when the per-robot part is a structured self-model.
