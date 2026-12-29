"""SCARA: command joint values in Webots and check the analytical FK.

World: worlds/scara_fk_check.wbt
  * No controllerArgs: moves through POSES, compares scripts/scara_fk.py with the TCP
    measured by the supervisor and writes results/fk_check_scara_fk_precision.csv.
  * controllerArgs "q1 q2 q4" (e.g. 0.4 0.6 -0.1): moves to that one pose and prints the result.
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from webots_arm import random_poses, run_fk_check  # noqa: E402

# Four hand-picked poses (q1 rad, q2 rad, q4 m) followed by 16 seeded random poses.
HAND_PICKED_POSES = [(0.0, 0.2, -0.05), (0.4, 0.6, -0.10), (-0.4, 0.4, -0.15), (0.7, 0.8, -0.16)]
# Random poses use the dataset joint ranges, except the shaft stops at -0.17 m: in this world
# the shaft end touches the floor below about q4 = -0.1726 m, and a blocked shaft would
# measure the contact rather than the kinematics.
SAMPLE_LIMITS = ((-0.73, 0.73), (0.0, 0.83), (-0.17, 0.0))
POSES = HAND_PICKED_POSES + random_poses("scara", SAMPLE_LIMITS, count=16, seed=1)

# Motor velocities: base_arm_motor, arm_motor (rad/s), shaft_linear_motor (m/s), shaft_rotation_motor.
VELOCITIES = (1.0, 1.0, 0.05, 1.0)

if __name__ == "__main__":
    run_fk_check("scara", POSES, VELOCITIES)
