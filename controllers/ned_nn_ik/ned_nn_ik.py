"""Target-tracking demo - Ned follows the red target sphere using the trained network.

World: worlds/ned_demo.wbt. Run the simulation and move DEF TARGET in the 3D view
(select it, then drag the translation arrows). Optional controllerArgs: small | medium | large.
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from webots_arm import run_target_tracking  # noqa: E402

VELOCITIES = (0.8,) * 6  # rad/s for joint_1..joint_6

if __name__ == "__main__":
    run_target_tracking("ned", VELOCITIES)
