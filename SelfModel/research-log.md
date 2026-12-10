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
