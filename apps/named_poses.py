#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Go to every named pose of the arm description through MoveGroup, in the description's order, then back to home.

Prints one line per step, ``[named_poses] step <n> <pose>: ok, error <e> rad``, where ``e`` is the largest joint
error between the measured joints and the pose once the move is done. A move that fails, or ends farther than
APP_ARRIVAL_TOLERANCE (rad; default: the contract's arrival tolerance, 0.02) from the pose, prints ``FAILED`` and
exits with status 1. After the last step it prints ``[named_poses] done: <n>/<n> within <tol> rad``.

MoveGroup reads the arm's ``arm_joint_state`` and sends its goals through the safety gate (arm controller
contract v1); the description is the one in ROBOT_DESCRIPTION.
"""

import os
import sys
from pathlib import Path

import numpy as np

SETTLE_S = 0.5  # keep reading arm_joint_state this long after a move before judging the arrival


def tolerance(env=os.environ) -> float:
    """Largest joint error (rad) that counts as arrived: the contract default, unless APP_ARRIVAL_TOLERANCE is set."""
    from dora_moveit.controller.messages import DEFAULTS

    return float(env.get("APP_ARRIVAL_TOLERANCE") or DEFAULTS.arrival_tolerance)


def named_poses(env=os.environ):
    """(chain name, [(pose name, joint values), ...]) of the description's first chain, in file order."""
    from dora_moveit.description.arm import load_arm_description

    chain = load_arm_description(Path(env["ROBOT_DESCRIPTION"])).chains[0]
    return chain.name, [(name, np.array(q, dtype=float)) for name, q in chain.named_poses.items()]


def main() -> None:
    from dora_moveit.workflow.move_group import MoveGroup

    tol = tolerance()
    chain, poses = named_poses()
    steps = poses + [("home", dict(poses)["home"])]
    group = MoveGroup(chain)
    for n, (name, goal) in enumerate(steps, start=1):
        ok = group.go(list(goal), wait=True, timeout=60.0)
        group._poll_until(lambda: False, timeout=SETTLE_S)
        q = np.array(group.get_current_joint_values())
        err = float(np.max(np.abs(q - goal)))
        if not ok or err > tol:
            why = "go() returned False" if not ok else f"error {err:.4f} rad > {tol} rad"
            print(f"[named_poses] step {n} {name}: FAILED ({why})", flush=True)
            group.shutdown()
            sys.exit(1)
        print(f"[named_poses] step {n} {name}: ok, error {err:.4f} rad", flush=True)
    print(f"[named_poses] done: {len(steps)}/{len(steps)} within {tol} rad", flush=True)
    group.shutdown()


if __name__ == "__main__":
    main()
