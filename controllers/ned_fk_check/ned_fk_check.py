"""Ned: command joint values in Webots and check the analytical FK.

World: worlds/ned_fk_check.wbt
  * No controllerArgs: moves through POSES, compares scripts/ned_fk.py with the TCP
    measured by the supervisor and writes results/fk_check_ned_fk_precision.csv.
  * controllerArgs "q1 q2 q3" (e.g. 0.0 0.4 0.5): moves to that one pose and prints the result.
The wrist joints joint_4..joint_6 are held at 0.
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from webots_arm import random_poses, run_fk_check  # noqa: E402

# Four hand-picked elbow-up poses (rad) followed by 16 seeded random poses
# drawn from the same joint ranges as the datasets (joint_3 > 0).
HAND_PICKED_POSES = [(-0.8, 0.2, 0.2), (0.0, 0.4, 0.5), (0.8, -0.2, 0.8), (-1.2, 0.6, 1.0)]
SAMPLE_LIMITS = ((-2.8, 2.8), (-0.8, 0.8), (0.0, 1.3))
POSES = HAND_PICKED_POSES + random_poses("ned", SAMPLE_LIMITS, count=16, seed=1)

VELOCITIES = (1.0,) * 6  # rad/s for joint_1..joint_6

if __name__ == "__main__":
    run_fk_check("ned", POSES, VELOCITIES)
