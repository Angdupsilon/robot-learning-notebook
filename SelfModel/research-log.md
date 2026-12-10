# Research Log

Chronological record of research decisions and actions. Append-only.

| # | Date | Type | Summary |
|---|------|------|---------|
| 1 | 2026-12-10 | bootstrap | Workspace created from the Project Design tab idea. Literature: KITE (decoder from kinematic model), GET-Zero (body graph given), HPT (per-robot stems from demos), Jacobian fields (self-model from random commands, no shared policy), Lipson full-body self-model. Gap: no shared-policy interface learned from exploration alone; no measurement of recovery after body change. 5 hypotheses (H1–H5). Proxy: median reach error, % of reach, 20 random 3–7 DoF arms. |
| 2 | 2026-12-10 | inner-loop | Built kinematic sim (src/arms.py): random DH arms, OU random-walk babbling at 10 Hz with 2 mm noise, MLP self-model, gradient IK. True-FK IK: ~0% error. |
| 3 | 2026-12-10 | inner-loop | EXPLORATORY. MLP self-model, 5 min babbling, random-init IK: 39% of reach. Diagnosis: fits babble data (1.2%) but 46% wrong on uniform joint samples; IK exploits off-manifold error. |
| 4 | 2026-12-10 | inner-loop | EXPLORATORY. IK seeded from 8 nearest remembered configs: 6–7% at 5 min, ≈ nearest-neighbour replay (7–8%). The MLP adds ~nothing over memory. |
| 5 | 2026-12-10 | inner-loop | EXPLORATORY. Learned kinematic chain (unknown DH + base pose + tool, 32 restarts): 0.07–0.09% at 5 min, 0.25–0.65% at 1 min. ~50× better than MLP. Caveat: exact model-class match in sim. |
| 6 | 2026-12-10 | inner-loop | Locked H1 protocol (commit a272e492), launched 20-arm sweep. |
| 7 | 2026-12-10 | inner-loop | Locked H2 protocol (commit 645aeba7) after a 1-arm smoke test (discarded): stale URDF 10–17%, fine-tuned self-model 0.6–2.1% after 15 s new babbling. Launched 20-arm sweep in two workers. |
| 8 | 2026-12-10 | inner-loop | H1 partial (4 arms): chain 11.5% / 4.9% / 0.35% / 0.11% of reach at 0.25 / 0.5 / 1 / 5 min; MLP-anchored tracks NN replay. Sharp identifiability threshold between 30 s and 60 s. |
| 9 | 2026-12-10 | bootstrap | Read CIALLO (per-robot 128-d embedding from a ≤10 s recording, still ~20 demos/task) and EXSM (per-robot self-model as interface to frozen VLAs, compiled from URDF; posted 2026-12-09). Neither learns the self-model from exploration. EXSM is the closest work; added to survey. |
| 10 | 2026-12-10 | inner-loop | H4 task env written (waypoint intent + IK interface). Expert ceiling only 30–75%: interface IK under-powered (fresh 32-restart IK solves every stalled target); IK branch flipping fixed with closest-solution tie-break; last_tgt bug fixed. Parked to prioritise H7. |
| 11 | 2026-12-10 | pivot | User added H7 (latent interface). Protocol locked (c2b8eb75) with an extra control: explicit pose intent, to separate "latent" from "richer effect space". |
| 12 | 2026-12-10 | inner-loop | H7 smoke test (1 arm, discarded): explicit 99–100%, latent 0–1%. Black-box inverse decoder overfits 5 min babbling even with noise-free raw effects (31% train / 180% held-out); orientation signal per step below noise with 3 cm keypoints. Amendments (4e7fd3f2): exploratory variant with 10 cm keypoints and 1 rad spread, latent_20min, and latent_sm (z → shared decoder → structured self-model). Launched locked + expl sweeps. |
| 13 | 2026-12-10 | inner-loop | Interim (EXPLORATORY until sweeps finish). H1 11/20 arms: chain <2% at 1 min on 11/11, <0.5% at 5 min on 10/11. H2 7/20 arms: stale URDF 9.6/14.3/17.4% (link/tool/lock); chain_ft at 6 s 3.6/5.2/1.5%, at 1 min 0.2–0.4%; scratch at 6 s ~42%. |
| 14 | 2026-12-10 | inner-loop | H7 interim (5–6/16 arms): leak probe passes (z 15–26% vs raw effect 84–91%, joints 98%, chance 6%). Pose success: pose_chain 98/84%, latent_sm 94/72%, xyz_chain 59/29%, black-box latent 0% (20-min decoder 4%) (locked/expl). |
| 15 | 2026-12-10 | inner-loop | H6 sent to icic-p7560 over Remote Control (user-approved push of main @ 5e219123). Remote runs it in conda env lerobot (torch 2.15/numpy 2.2.6, CPU, nice 19). |
| 16 | 2026-12-10 | inner-loop | H4 dev: hover/descend limit cycle fixed with 2 cm Cartesian steps; committed global IK plan for blocked lines. Ceiling 87–92% on 5–6 joint arms (4-joint 57%: script/workspace mismatch → H4 uses 5–7 joints). BC policy restructured to choose waypoints among scene points: 0% → 87–92% (= expert). Protocol locked (4bc14162); prep + 2 workers launched. |
