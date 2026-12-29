"""Target-tracking demo - SCARA follows the red target sphere using the trained network.

World: worlds/scara_demo.wbt. Run the simulation and move DEF TARGET in the 3D view
(select it, then drag the translation arrows). Optional controllerArgs: small | medium | large.
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from webots_arm import run_target_tracking  # noqa: E402

# base_arm_motor, arm_motor (rad/s), shaft_linear_motor (m/s), shaft_rotation_motor (rad/s).
VELOCITIES = (1.0, 1.0, 0.08, 1.0)

if __name__ == "__main__":
    run_target_tracking("scara", VELOCITIES)
