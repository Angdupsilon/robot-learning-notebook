"""Additional practice (not part of the ETH homework): does a policy pick a side, or average?

1. Runs full episodes and counts which side of the obstacle the cube passed on.
2. Freezes two states (the start, and the cube just lifted) and samples 50 action chunks
   from each. An MSE policy returns the same chunk every time. A policy that has learned
   both routes should split into two groups.

Works with any checkpoint that hw3's load_checkpoint can open.

Run from this folder, inside hw3's .venv:
    python check_routes.py --checkpoint checkpoints/single_cube/best_model_ee_xyz_obstacle.pt
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from generate_demos import GRIP_CLOSED, GRIP_OPEN, XML_PATH, Demo
from hw3.eval_utils import (
    apply_action,
    check_cube_out_of_bounds,
    check_success,
    infer_action_chunk,
    load_checkpoint,
)
from hw3.sim_env import SO100SimEnv

HALF_WIDTH = 0.035  # half the obstacle's width along x, in metres


def run_episode(env, policy, max_steps: int) -> tuple[str, bool, list[float]]:
    """Returns (side, reached the bin, seconds spent per action chunk)."""
    model, normalizer, _, state_keys, action_keys = policy
    obs = env.reset()
    side, queue, times = "blocked", [], []
    for _ in range(max_steps):
        if not queue:
            t0 = time.perf_counter()
            queue = list(infer_action_chunk(model, normalizer, obs, state_keys, torch.device("cpu")))
            times.append(time.perf_counter() - t0)
        before = obs["cube"][:3].copy()
        apply_action(env, queue.pop(0), action_keys)
        obs = env.step()
        cube, wall = obs["cube"][:3], obs["obstacle"]
        if before[1] < wall[1] <= cube[1]:  # the cube just crossed the obstacle's line
            offset = cube[0] - wall[0]
            side = "near" if offset < -HALF_WIDTH else "far" if offset > HALF_WIDTH else "over"
        if check_success(env):
            return side, True, times
        if check_cube_out_of_bounds(env):
            break
    return side, False, times


def lifted_state(env) -> dict[str, np.ndarray]:
    """Use the script to grab and lift the cube, then stop at the choice."""
    env.reset()
    cube, wall_x = env.get_cube_state()[:3], env.get_obstacle_pos()[0]
    demo = Demo(env, speed=0.02)
    demo.grip(0.0, GRIP_OPEN, 5)
    demo.move([wall_x - 0.13, 0.52, 0.12])
    demo.move([wall_x - 0.13, 0.40, 0.12])
    demo.move([cube[0] - 0.01, cube[1], 0.12])
    demo.move([cube[0] - 0.01, cube[1], 0.045], speed=0.01)
    demo.grip(GRIP_OPEN, GRIP_CLOSED, 8)
    demo.hold(3)
    demo.move([cube[0] - 0.01, cube[1], 0.09], speed=0.015)
    return env.get_obs()


def plot_samples(
    paths: np.ndarray, start: np.ndarray, wall: np.ndarray, label: str
) -> np.ndarray:
    """Top-down view in cm: each line is where one sampled chunk would move the hand."""
    size, scale = 720, 1500  # pixels, pixels per metre
    img = np.full((size, size, 3), 255, np.uint8)
    # Screen right = away from the robot's base (+x), screen up = toward the bin (+y)
    px = lambda p: (
        int(size / 2 + (p[0] - wall[0]) * scale),
        int(size * 0.62 - (p[1] - wall[1]) * scale),
    )
    cv2.rectangle(
        img,
        px((wall[0] - HALF_WIDTH, wall[1] + 0.01)),
        px((wall[0] + HALF_WIDTH, wall[1] - 0.01)),
        (200, 90, 80),
        -1,
    )
    for path in paths:
        pts = np.array([px(p) for p in np.vstack([start[None], path])], np.int32)
        cv2.polylines(img, [pts], False, (40, 120, 240), 2, cv2.LINE_AA)
    cv2.circle(img, px(start), 8, (40, 40, 200), -1, cv2.LINE_AA)
    font = cv2.FONT_HERSHEY_SIMPLEX
    for text, y in (
        (f"{len(paths)} sampled chunks from one state: {label}", 34),
        ("top view   blue: obstacle   red dot: hand   orange: paths", 62),
    ):
        cv2.putText(img, text, (20, y), font, 0.65, (40, 40, 40), 1, cv2.LINE_AA)
    cv2.putText(img, "near side", (20, size - 20), font, 0.65, (40, 40, 40), 1, cv2.LINE_AA)
    cv2.putText(img, "far side", (size - 110, size - 20), font, 0.65, (40, 40, 40), 1, cv2.LINE_AA)
    return img


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--num-episodes", type=int, default=100)
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--samples", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    policy = load_checkpoint(args.checkpoint, torch.device("cpu"))
    policy[0].eval()
    env = SO100SimEnv(XML_PATH, control_hz=10.0, seed=args.seed)

    results = [run_episode(env, policy, args.max_steps) for _ in range(args.num_episodes)]
    print(f"\n{'route':8s} {'episodes':>8s} {'reached bin':>12s}")
    for side in ("near", "far", "over", "blocked"):
        wins = [ok for s, ok, _ in results if s == side]
        print(f"{side:8s} {len(wins):8d} {sum(wins):12d}")
    print(f"{'total':8s} {len(results):8d} {sum(ok for _, ok, _ in results):12d}")
    chunk_ms = 1000 * np.median([t for _, _, times in results for t in times])
    print(f"Time to produce one action chunk: {chunk_ms:.1f} ms (median)")

    model, normalizer, _, state_keys, _ = policy
    env = SO100SimEnv(XML_PATH, control_hz=10.0, seed=args.seed)
    print(f"\nFrozen states, {args.samples} samples each: where the hand ends, next to the obstacle")
    plots = []
    for label, obs in (("start", env.reset()), ("just lifted", lifted_state(env))):
        chunks = np.stack(
            [
                infer_action_chunk(model, normalizer, obs, state_keys, torch.device("cpu"))
                for _ in range(args.samples)
            ]
        )
        paths = obs["ee"][:3] + np.cumsum(chunks[:, :, :3], axis=1)
        end_x = paths[:, -1, 0] - obs["obstacle"][0]
        near, far = (end_x < -HALF_WIDTH).sum(), (end_x > HALF_WIDTH).sum()
        print(f"  {label:12s} near {near:3d}   middle {len(end_x) - near - far:3d}   far {far:3d}")
        plots.append(plot_samples(paths, obs["ee"][:3], obs["obstacle"], label))
    out = args.checkpoint.with_name(args.checkpoint.stem + "_samples.png")
    cv2.imwrite(str(out), cv2.hconcat(plots))
    print(f"  plot: {out}")


if __name__ == "__main__":
    main()
