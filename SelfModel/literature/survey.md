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

### EXSM: A Compiled Physical Self-Model Framework for Embodied Foundation Models (Gu & Yan, arXiv 2612.14455, 9 Dec 2026)
- A typed self-model **compiled from the URDF** + physics law library + controller config; port-Hamiltonian forward model; online posterior over body/world parameters during deployment. A 6.4M flow-matching encoder fills values the sources leave open (pretrained on descriptions + randomized bodies).
- The self-model replaces the input side (proprio, embodiment index) and output side (IK / joint readout) of **six frozen VLAs / world-action models** (0.9B–7.67B). Zero-shot onboarding, no target demos.
- MuJoCo: trains on 7 arms (SO-ARM101, Kinova Gen3, iiwa, OpenMANIPULATOR-X, WidowX, Niryo, CR5), holds out FR3, UR5e; also Go2, Crazyflie, Allegro. Physical SO-ARM101 for effort channel only.
- Body changes: grasp = mode switch adding mass; joint jam flagged as an "unknown-event" token; slow drift via forgetting factor. No tool-swap / link-change evaluation in the part read.
- **Relation: the closest paper to ours, posted the day before this project started.** Same interface idea (self-model between body and frozen foundation policy). The difference is exactly our claim: theirs starts from the URDF; ours is learned from the robot's own motion. Our H2 (link change, tool, lock) and H6 (sag/backlash a URDF ignores) are the experiments that separate the two. Must cite and compare; consider EXSM-style "URDF + online posterior" as a third baseline.
- https://arxiv.org/abs/2612.14455

### CIALLO: Learning Shared Intent Representations for Cross-Embodiment Manipulation (Tsinghua, arXiv 2611.13732, Nov 2026)
- Shared action codec maps action chunks + visual change + instruction into a shared intent space; pretrained on 8 embodiments.
- Per robot: a 128-d "essential vector" + arm/axis embeddings, **fitted from one ≤10 s recording** with shared weights frozen (~30 GPU-min). The policy (Qwen3.5-4B + intent projector) is then trained on ~20 demos per task.
- Real: SO-101 and Piper, 76.7% vs 70.0% for fine-tuned π0.
- **Relation:** fast per-robot calibration, but the per-robot part is an opaque embedding (not a self-model you can query for reach or limits), it still needs task demos, and body change is not studied. Their 10 s recording is a useful reference point for our babbling budget (our chain needs ~60 s; H3 amortized inference could close the gap).
- https://arxiv.org/abs/2611.13732

## Adjacent

- **IGRD** (2611.04522), **Nexus-VLA** (2610.42021), **Demo-JEPA** (2605.20811): shared intent latents for human→robot transfer. Intent-space literature is crowded; our novelty must be on the self-model side, not the intent side.
- **Mirage** (cross-painting), **Shadow** (segmentation masks): visual tricks for zero-shot transfer between similar arms; no body model.
- **Latent-space alignment** (arXiv 2406.01968): per-target encoders/decoders into a shared latent, no target demos at deploy.
- **Embodiment scaling laws in locomotion** (Ai, Dai et al.): training on more procedurally generated bodies → better zero-shot to new bodies. Supports "simulated randomized bodies" data plan.
- **π0 / π0.7**: shared action expert with padded action dims; new robot = fine-tune.

## For H2b (change detection) and H5 (capability interface) — added 2026-12-10

### Resilient Machines Through Continuous Self-Modeling (Bongard, Zykov, Lipson, Science 314(5802):1118–1121, 2006)
- Legged robot infers its own structure from actuation–sensation data with competing candidate self-models;
  after a leg part is removed it re-models and finds a new gait. DOI differs across sources
  (10.1126/science.1133687 vs …1131412): verify before citing.
- Relevance to H2b: the original "notice the body changed, re-model" loop. Ours differs in detecting the change
  from routine task operation (prediction vs camera) rather than dedicated exploration, and in the model class
  (learned kinematic chain) and the shared-policy setting.

### Task-agnostic self-modeling machines (Kwiatkowski & Lipson, Science Robotics 4(26) eaau9354, 2019)
- 4-DoF arm, ~1000 random trajectories → deep forward self-model; pick-and-place 100% closed loop, 44% open loop.
  Simulated damage (deformed 3D-printed part): the robot detected the change and retrained. (Press-level summary;
  full text not read.)
- Relevance: black-box self-model with ~100k samples vs our structured chain from ~600; their damage detection is
  the H2b precedent.

### RAM — morphology-conditioned reachability network (arXiv 2606.09108, Jun 2026) — from search summary, not read
- Implicit network conditioned on morphology as a fast, differentiable stand-in for pose reachability, generalising
  to unseen morphologies. Relevance to H5: capability from the robot *description*; ours would come from the
  self-model learned by exploration. Read before H5 is locked.

### Other H5-adjacent leads (not read)
- DexFormer 2.0 (arXiv 2611.20273): one dexterous-grasp policy over 24 arm–hand combinations, morphology via
  validity masks.
- A Jul 2026 preprint (preprints.org 202607.0911) arguing morphology-invariant symbolic plans + grounded skills
  transfer better than reactive policies; capability gaps handled at the planning level.

## Gaps this project targets

1. Every zero-shot cross-embodiment method either **needs a body description** (KITE, GET-Zero, EXSM) or **needs demos on the new body** (HPT, π0 fine-tuning).
2. Self-models learned from exploration (Lipson, Jacobian fields) exist but are **not used as the interface to a shared foundation policy**.
3. **Changed bodies** (tool, damage, swapped gripper) break description-based decoders silently; nobody measures how fast a learned interface recovers vs. the stale description.
4. Open question no one answers: **how much babbling is enough**, and whether a self-model *prior* shared across bodies cuts that time.
