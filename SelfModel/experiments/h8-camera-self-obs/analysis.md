# H8 analysis — camera self-observation on the MuJoCo SO-100 (final, 10 seeds)

Data: `data/h8_camera_{00-05,05-10}.csv` (170 rows: 10 seeds × 4 budgets × 4 learned conditions + 1 ceiling row per
seed). Logs in `results/`. Locked protocol: commit 397ba8e9.

**Sanity checks.**
- The ceiling (true joint angles, true FK) reaches 0.31 mm (0.08% of the 0.375 m reach). Execution under PD control
  and gravity, with 3 encoder re-commands, is accurate.
- The camera detects the marker in 56–81% of babbling frames (per seed). The detection error has a median of
  0.55–0.66 mm and a mean bias of 0.2–0.44 mm along the camera's depth axis.
- The fit RMSE is 1.26 mm with the camera at 5 min, against 3.46 mm with the oracle tracker. The oracle's 2 mm
  per-axis noise gives 3.46 mm, so the camera is *less noisy* than the tracker.

## Results (mean over 10 seeds)

| babbling | targets inside the babbled range | camera chain | oracle chain (tracker + 2 mm) | camera MLP + anchored IK | camera NN replay |
|---|---|---|---|---|---|
| 0.5 min | 2% | 22.7% (85 mm) | 19.3% | 31.8% | 55.9% |
| 1 min | 9% | 10.1% (38 mm) | 5.5% | 21.6% | 41.4% |
| 2 min | 33% | 1.86% (7.0 mm) | 0.98% | 10.2% | 25.4% |
| 5 min | 79% | **0.38% (1.4 mm)** | 0.16% | 3.6% | 15.4% |

Median reach error, % of reach (mm in brackets). The camera conditions use the frames the camera detected (155, 309,
705 and 1950 samples). The oracle uses every frame (300 to 3000).

Error on targets *inside* the babbled joint range (mm): camera chain 18.6 / 4.8 / 1.4 at 1 / 2 / 5 min, oracle chain
10.3 / 2.6 / 0.55.

## Predictions (CONFIRMATORY)

1. **Camera chain < 1% at 2 min on ≥ 9/10 seeds — REFUTED.** 4/10 seeds at 2 min (0.20–4.3%). At 5 min it holds on
   8/10 seeds; the other two are at 1.05% and 1.11%.
2. **Camera chain ≤ 1/5 of the camera MLP at every budget ≥ 1 min — PARTLY SUPPORTED.** The ratio of means is 0.47
   at 1 min (fails), 0.18 at 2 min and 0.10 at 5 min (holds). Per seed: 2/10, 6/10 and 8/10.
3. **Camera/oracle ratio larger at 5 min than at 1 min — SUPPORTED as specified, weakly.** The mean ratio is 1.95 at
   1 min and 2.5 at 5 min, but per seed it holds on only 6/10. The 2-min ratio (5.2) is dominated by two seeds.

## What it means

- **The structured self-model works with a camera on a realistic arm.** It reaches 1.4 mm after 5 min of babbling,
  with no URDF and without the real joint frames being in DH form. It runs under gravity, PD control and
  self-occlusion, using only a colour-thresholded marker in an RGB-D image. The chain stays ~10× better than the
  black-box MLP at 5 min, as in H1.
- **The 2-minute budget from the kinematic sim does not transfer.** Most of the gap is *coverage*, not the camera.
  The SO-100's joints have large ranges, and PD-tracked babbling sweeps them slowly: at 2 min only a third of the
  test targets lie inside the babbled joint range. Because IK is confined to the learned limits, the rest cannot be
  reached accurately. Even the oracle tracker reaches only 0.98% at 2 min. The real-arm budget is ~5 min, or
  babbling should be designed for coverage.
- **The camera's floor is bias and missing frames, not noise.** The camera is less noisy than the tracker yet ends
  2.5× worse at 5 min (1.4 vs 0.55 mm inside the range). The remaining error is systematic:
  - a depth bias of ~0.4 mm;
  - configuration-dependent partial occlusion that passes the 80% area test;
  - a third of the frames lost, which removes whole regions of joint space.

  A parametric model averages away zero-mean noise but not this, which is the mechanism P3 was written to test.
- Practical consequences for a real robot: babble longer or plan for coverage; reject frames more strictly or model
  the depth bias (a constant camera-frame offset could be learned as part of the camera pose).
