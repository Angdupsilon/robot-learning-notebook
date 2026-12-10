# Literature survey — learned self-model for cross-embodiment control

Bootstrap pass, 2026-12-10. One entry per paper: what it does, and where it sits relative to our claim
("the only per-robot part is a self-model learned from free exploration, with no URDF and no demos, and it re-learns when the body changes").

## Closest work

### KITE: Decoupling Kinematics and Interaction for Zero-Shot Cross-Embodiment Manipulation (arXiv 2606.22113, Jun 2026)
- Shared task-reasoning policy + embodiment-specific motor controller, linked by a learned latent of *interaction intent* (contact patterns).
- New robot = new action decoder **built from its kinematic model**; no new demos. Target-task demos in decoder training gave no material gain. Ground-truth intents ablation: decoder rarely the bottleneck.
- Simulation only.
- **Relation:** our architecture is the same split. Difference: our decoder is learned from babbling, needs no kinematic model, and can update when the body changes. KITE is the primary baseline ("URDF decoder").
- https://arxiv.org/abs/2606.22113

### GET-Zero: Graph Embodiment Transformer (Patel & Song, Stanford, 2024; arXiv 2407.15002)
- Joint-graph attention bias, one token per joint, plus a self-modeling head predicting forward kinematics as an auxiliary loss. Zero-shot to unseen graph structure / link lengths (+20% over MetaMorph/Amorpheus). Dexterous in-hand rotation.
- Body structure is **given** (graph + link lengths as input); self-modeling is an auxiliary loss, not the interface.
- https://arxiv.org/abs/2407.15002

### HPT: Heterogeneous Pre-trained Transformers (Wang, Chen, He et al., MIT/Meta, NeurIPS 2024)
- Per-embodiment stems (proprio + vision tokenizers) and heads around a shared trunk. New robot = new stem/head trained on **demonstrations**.
- **Relation:** baseline "HPT-style stem fine-tuned with N demos".

### Controlling diverse robots by inferring Jacobian fields (Li, Sitzmann, Rus et al., Nature 2025; arXiv 2407.08722)
- From a single camera image, infers a 3D field of how every point moves per actuator command (visuomotor Jacobian). Trained on 2–3 h of multi-view video of random commands. Controls soft hands, compliant wrist, low-cost arm at ~12 Hz.
- **Relation:** strongest evidence a self-model can be learned from random commands alone. They do not connect it to a shared, language/vision-conditioned policy. Our contribution is the *interface*: plugging such a self-model under a frozen shared policy.
- https://arxiv.org/abs/2407.08722

### Full-Body Visual Self-Modeling of Robot Morphologies (Chen, Kwiatkowski, Vondrick, Lipson, Science Robotics 2022; arXiv 2111.06389)
- Implicit occupancy self-model (joint angles + query point → occupied?) learned from 5 cameras. ~1% of workspace accuracy. Detects and recovers from damage.
- **Relation:** self-model from exploration, damage recovery. No shared policy across bodies.
- https://arxiv.org/abs/2111.06389

## Adjacent

- **CIALLO** (arXiv 2611.13732, Nov 2026): shared intent representations for cross-embodiment manipulation. Abstract not retrieved yet — TODO read; may be a close competitor.
- **IGRD** (2611.04522), **Nexus-VLA** (2610.42021), **Demo-JEPA** (2605.20811): shared intent latents for human→robot transfer. Intent-space literature is crowded; our novelty must be on the self-model side, not the intent side.
- **EXSM** (arXiv 2612.14455, Dec 2026, unverified — one search hit, second search found nothing): "compiled" self-model from URDF/MJCF + physics library, updated online. Still starts from the description file. TODO verify.
- **Mirage** (cross-painting), **Shadow** (segmentation masks): visual tricks for zero-shot transfer between similar arms; no body model.
- **Latent-space alignment** (arXiv 2406.01968): per-target encoders/decoders into a shared latent, no target demos at deploy.
- **Embodiment scaling laws in locomotion** (Ai, Dai et al.): training on more procedurally generated bodies → better zero-shot to new bodies. Supports "simulated randomized bodies" data plan.
- **π0 / π0.7**: shared action expert with padded action dims; new robot = fine-tune.

## Gaps this project targets

1. Every zero-shot cross-embodiment method either **needs a body description** (KITE, GET-Zero, EXSM) or **needs demos on the new body** (HPT, π0 fine-tuning).
2. Self-models learned from exploration (Lipson, Jacobian fields) exist but are **not used as the interface to a shared foundation policy**.
3. **Changed bodies** (tool, damage, swapped gripper) break description-based decoders silently; nobody measures how fast a learned interface recovers vs. the stale description.
4. Open question no one answers: **how much babbling is enough**, and whether a self-model *prior* shared across bodies cuts that time.
