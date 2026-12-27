"""Additional practice (not part of the ETH homework): scripted demos for the HW3 obstacle task.

A short script drives the simulated arm instead of a person: pick up the cube, carry it
past the obstacle, drop it in the bin. Half the demos pass on the NEAR side (between the
obstacle and the robot's base) and half on the FAR side. Right after the lift, the same
state therefore has two good answers, which is what an MSE policy averages.

The data uses the same arrays, control rate and actions as record_teleop_demos.py, so
hw3's compute_actions.py, train.py and eval.py work on it unchanged.

Run from this folder, inside hw3's .venv:
    python generate_demos.py                      # 100 demos per side
    python generate_demos.py --near 180 --far 20  # an unbalanced set
    python generate_demos.py --full-route         # far demos also reach the cube from the far side
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from hw3.eval_utils import check_success
from hw3.sim_env import JOINT_NAMES, SO100SimEnv
from hw3.teleop_utils import ZarrEpisodeWriter
from so101_gym.constants import ASSETS_DIR

HERE = Path(__file__).resolve().parent
HW3 = HERE.parents[1] / "hw3_imitation_learning"
XML_PATH = ASSETS_DIR / "so100_transfer_cube_obstacle_ee.xml"

GRIP_OPEN, GRIP_CLOSED = 0.8, -0.17
GRASP = (-0.01, 0.004, 0.045)  # hand relative to the cube (x, y), and height above the table
# How far out (metres from the obstacle's centre) the arm reaches on the far side. Closer in,
# the forearm hits the upper block. Further out, the arm runs out of reach and the hand lags.
FAR_X = (0.125, 0.14)
NEAR_X = (0.13, 0.15)
PASS_Z = (0.125, 0.135)  # height while passing, the same on both sides
HOLD_AFTER_RELEASE = 30  # steps; the dataset drops each episode's last chunk_size - 1 starts


class Demo:
    """Drives the arm through waypoints and remembers every step."""

    def __init__(self, env: SO100SimEnv, speed: float) -> None:
        self.env = env
        self.speed = speed  # metres per control step (10 steps per second)
        self.target = env.data.mocap_pos[env.mocap_id].copy()
        self.steps: list[tuple[np.ndarray, ...]] = []

    def tick(self) -> None:
        """Record the state and current command, then advance one step (same order as teleop)."""
        obs = self.env.get_obs()
        command = self.env.data.ctrl[self.env.act_ids[-1]]
        self.steps.append(
            (
                obs["joints"],
                obs["ee"],
                obs["cube"],
                obs["gripper"],
                np.array([command]),
                obs["obstacle"],
            )
        )
        self.env.step()

    def move(self, point, speed: float | None = None, settle: int = 3) -> None:
        """Slide the target to `point`, then wait up to `settle` steps for the arm to catch up."""
        speed = speed or self.speed
        point = np.asarray(point, dtype=np.float64)
        while (dist := np.linalg.norm(point - self.target)) > 1e-6:
            self.target = self.target + (point - self.target) * min(1.0, speed / dist)
            self.env.set_mocap_pos(self.target)
            self.tick()
        for _ in range(settle):
            if np.linalg.norm(self.target - self.env.get_ee_pos()) < 0.004:
                break
            self.tick()

    def grip(self, start: float, end: float, steps: int) -> None:
        for g in np.linspace(start, end, steps):
            self.env.set_gripper(float(g))
            self.tick()

    def hold(self, steps: int) -> None:
        for _ in range(steps):
            self.tick()


def run_demo(
    env: SO100SimEnv, side: str, rng: np.random.Generator, full_route: bool = False
) -> tuple[Demo, bool]:
    """One pick-and-place. `side` only changes the waypoints next to the obstacle."""
    env.reset()
    cube, bin_xy = env.get_cube_state()[:3], env.get_goal_pos()[:2]
    obstacle_x = env.get_obstacle_pos()[0]
    demo = Demo(env, speed=rng.uniform(0.017, 0.022))

    # Small variations, so the demos are not copies of each other
    # With full_route, far demos also go in on the far side (a second choice, at the start)
    enter_side = 1 if full_route and side == "far" else -1
    enter_x = obstacle_x + enter_side * rng.uniform(0.125, 0.14)
    pass_x = obstacle_x + (-rng.uniform(*NEAR_X) if side == "near" else rng.uniform(*FAR_X))
    pass_z = rng.uniform(*PASS_Z)
    grasp = cube[:2] + np.array(GRASP[:2])
    drop = np.array([bin_xy[0] - 0.01, bin_xy[1]])

    # 1. Reach around the obstacle to the cube (near side, unless full_route)
    demo.grip(0.0, GRIP_OPEN, 5)
    demo.move([enter_x, 0.52, rng.uniform(0.11, 0.13)])
    demo.move([enter_x, 0.40, rng.uniform(0.11, 0.13)])
    # Aim slightly wrong, then correct. Without this every demo looks the same near the
    # cube, and a policy never sees how to recover from being a little off.
    demo.move([*(grasp + rng.uniform(-0.02, 0.02, 2)), rng.uniform(0.09, 0.13)], settle=0)
    demo.move([*grasp, 0.085], speed=0.012)
    # 2. Grab and lift
    demo.move([*grasp, GRASP[2]], speed=0.01)
    demo.grip(GRIP_OPEN, GRIP_CLOSED, 8)
    demo.hold(3)
    demo.move([*grasp, 0.09], speed=0.015)
    # 3. THE CHOICE: same state up to here, then one side or the other
    demo.move([pass_x, 0.39, pass_z], speed=0.02)
    demo.move([pass_x, 0.53, pass_z], speed=0.02)
    # 4. Over the bin, down, release, wait
    demo.move([*drop, 0.16])
    demo.move([*drop, 0.09], speed=0.015)
    demo.grip(GRIP_CLOSED, GRIP_OPEN, 10)
    demo.hold(HOLD_AFTER_RELEASE)
    return demo, check_success(env)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--near", type=int, default=100, help="Near-side demos to keep.")
    parser.add_argument("--far", type=int, default=100, help="Far-side demos to keep.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--full-route",
        action="store_true",
        help="Far demos also reach the cube from the far side, not only carry it back that way.",
    )
    args = parser.parse_args()

    data_dir = HERE / "data"
    raw = data_dir / "raw" / "scripted_two_routes.zarr"
    processed = data_dir / "processed_ee_xyz.zarr"
    for old in (raw, processed):
        if old.exists():
            shutil.rmtree(old)

    env = SO100SimEnv(XML_PATH, control_hz=10.0, seed=args.seed)
    rng = np.random.default_rng(args.seed)
    writer = ZarrEpisodeWriter(raw, joint_dim=len(JOINT_NAMES), flush_every=512)

    need = {"near": args.near, "far": args.far}
    tried = {"near": 0, "far": 0}
    kept: list[str] = []
    while any(need.values()):
        # Alternate at random between the sides that still need demos
        side = str(rng.choice([s for s in need if need[s] > 0]))
        tried[side] += 1
        demo, ok = run_demo(env, side, rng, args.full_route)
        if not ok:
            continue  # only successful demos are saved
        for step in demo.steps:
            writer.append(*step)
        writer.end_episode()
        kept.append(side)
        need[side] -= 1
    writer.set_attrs(
        control_hz=10.0,
        source="scripted",
        sides=kept,
        seed=args.seed,
        full_route=args.full_route,
    )

    for side in tried:
        print(f"{side:4s}: kept {kept.count(side)} of {tried[side]} tries")

    subprocess.run(
        [
            sys.executable,
            str(HW3 / "scripts" / "compute_actions.py"),
            *("--action-space", "ee"),
            *("--datasets-dir", str(raw.parent)),
            *("--output", str(processed)),
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
