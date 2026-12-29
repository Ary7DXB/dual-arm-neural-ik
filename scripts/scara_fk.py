"""Analytical forward kinematics of the Epson SCARA T6 (position only).

Input:  active joints (q1, q2, q4)
          q1 = base_arm_motor      [rad]  base rotation
          q2 = arm_motor           [rad]  second arm rotation
          q4 = shaft_linear_motor  [m]    0 = shaft fully up, -0.2 = fully down
        shaft_rotation_motor (q3, tool yaw) is ignored: it does not move the TCP position.
Output: TCP (x, y, z) in metres, expressed in the ScaraT6 (DEF ARM) frame.

The TCP is the end of the shaft (the handSlot). Using the ScaraT6 link offsets:

    p = [0.060, 0, 0.220] + Rz(q1) ( [0.310, 0.005, -0.004] + Rz(q2) [0.2545, -0.005, q4 - 0.034] )

Both revolute joints rotate about the vertical z axis, so the x/y position is a
planar two-link chain and z only depends on the shaft: z = 0.220 - 0.004 - 0.034 + q4.
Expanding Rz(q1) Rz(q2) = Rz(q1 + q2) gives the closed form below.
"""

import math


def forward_kinematics(joints):
    """Return the SCARA TCP position (x, y, z) in metres for active joints (q1, q2, q4)."""
    q1, q2, q4 = joints
    return (
        # x: base offset + link 1 rotated by q1 + link 2 rotated by (q1 + q2)
        0.060 + 0.310 * math.cos(q1) - 0.005 * math.sin(q1)
        + 0.2545 * math.cos(q1 + q2) + 0.005 * math.sin(q1 + q2),
        # y: same chain projected on the y axis
        0.310 * math.sin(q1) + 0.005 * math.cos(q1)
        + 0.2545 * math.sin(q1 + q2) - 0.005 * math.cos(q1 + q2),
        # z: 0.220 - 0.004 - 0.034 = 0.182, plus the (negative) shaft displacement
        0.182 + q4,
    )


if __name__ == "__main__":
    example = (0.4, 0.6, -0.10)
    print(f"SCARA FK{example} -> {forward_kinematics(example)}")
