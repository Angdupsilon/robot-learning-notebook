# Additional practice: two-route demos (HW3 obstacle task)

Not part of the ETH homework. Used on Days 56 and 58 of the study plan.

A script records the obstacle pick-and-place demos, so nobody has to teleoperate. Half pass
on the **near** side of the obstacle (toward the robot's base) and half on the **far** side.
Right after the lift, the same state has two good answers. An MSE policy averages them and
heads for the obstacle.

| File | What it does |
|---|---|
| `generate_demos.py` | Records the demos and runs HW3's `compute_actions.py` on them |
| `check_routes.py` | Counts near / far / blocked, times one action chunk, and plots 50 samples from two frozen states (the start, and the cube just lifted) |

Your own demos and HW3 checkpoints are not touched. Everything is saved in this folder
(`data/` and `checkpoints/`, both ignored by git).

## Run it

```bash
cd ethz-course-2026/hw3_imitation_learning && source .venv/bin/activate
cd ../additional_practice/two_route_demos      # stay here for every command below

python generate_demos.py                       # 100 demos per side, under a minute

python ../../hw3_imitation_learning/scripts/train.py \
    --zarr data/processed_ee_xyz.zarr \
    --state-keys state_ee_xyz state_gripper "state_cube[:3]" state_obstacle \
    --action-keys action_ee_xyz action_gripper

python check_routes.py --checkpoint checkpoints/single_cube/best_model_ee_xyz_obstacle.pt
```

**Train from this folder, not from `hw3_imitation_learning`.** `train.py` always saves to
`./checkpoints/single_cube/`, so running it there would overwrite your Day 48 model.

## Adding your diffusion head

`check_routes.py` works on any policy that `train.py` can save. Three places in HW3 to change:

1. `hw3/model.py`: a new `BasePolicy` subclass with `compute_loss` (the noise loss) and
   `sample_actions` (the denoising loop, returning `(batch, chunk_size, action_dim)`).
2. `hw3/model.py`: a branch for it in `build_policy`.
3. `scripts/train.py`: its name in the `--policy` choices.

## Reading the results

- **Look at the routes first, then the bin.** "Reached bin" also depends on the gripper, which
  sometimes drops the cube, mostly on the far side. That can hide what the policy learned.
- MSE reference run (seed 0, 100 episodes): 44 near, 20 far, 36 blocked, 37 in the bin. All 50
  "just lifted" samples were identical and pointed at the obstacle.
- Your Day 48 success rate used different demos, so don't compare against it.

## Things to try

- `python generate_demos.py --full-route`: far demos also reach the cube from the far side. This
  adds a second choice at the very start, so it is a harder test. Do the default set first. In the
  MSE reference run, blocked episodes rose from 36 to 68.
- `python generate_demos.py --near 180 --far 20`: does the policy keep the 90/10 split?
- `FAR_X` at the top of `generate_demos.py` sets how far out the arm reaches. Closer in, the
  forearm hits the upper block. Further out, the arm runs out of reach and the hand lags.
