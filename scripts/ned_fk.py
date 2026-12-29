"""Analytical forward kinematics of the Niryo Ned (position only).

Input:  active joints (q1, q2, q3) in radians
          q1 = joint_1  waist / base yaw
          q2 = joint_2  shoulder pitch
          q3 = joint_3  elbow pitch
        The wrist joints (joint_4, joint_5, joint_6) are fixed at 0 and are not inputs.
Output: TCP (x, y, z) in metres, expressed in the NedArm (DEF ARM) base frame.
        The TCP is the end of the link from the elbow to the first wrist motor.

Derivation (shoulder and elbow both pitch in the same vertical plane):
  1. Work in the upper-arm frame of joint_2. The shoulder-to-elbow vector is (A, B);
     the elbow-to-TCP vector (U, V) is rotated by the elbow angle q3, so the
     shoulder-to-TCP vector in that frame is
         (wx, wy) = (A, B) + Rot(q3) (U, V)
  2. Rotate by the shoulder pitch q2 into the vertical plane of the arm. At q2 = 0 the
     upper arm points straight up (wx along +z) and wy points horizontally outward:
         radial = wy cos q2 + wx sin q2      (horizontal distance from the base axis)
         z      = H + wx cos q2 - wy sin q2  (H = shoulder height above the base)
  3. Rotate that plane by the waist yaw q1. Unlike the usual convention, Ned's q1 = 0
     points along +y (not +x), so
         x = -radial sin q1,   y = radial cos q1
"""

import math

# Shoulder height above the base frame: base->joint_1 (0.1065) + joint_1->joint_2 (0.0650).
H = 0.1065 + 0.0650
# Shoulder-to-elbow vector (A, B) in the upper-arm frame.
A = 0.221
B = 0.012
# Elbow-to-TCP vector (U, V) in the forearm frame, as read from the Webots TCP marker.
# Equal to the nominal values (0.03185, 0.23000) to within 1e-7 m.
U = 0.0318503164
V = 0.22999994


def forward_kinematics(joints):
    """Return the Ned TCP position (x, y, z) in metres for active joints (q1, q2, q3)."""
    q1, q2, q3 = joints

    # Step 1: shoulder-to-TCP vector in the upper-arm frame (elbow rotation q3).
    wx = A + U * math.cos(q3) - V * math.sin(q3)
    wy = B + U * math.sin(q3) + V * math.cos(q3)

    # Step 2: shoulder pitch q2 maps it to (radial distance, height).
    radial = wy * math.cos(q2) + wx * math.sin(q2)
    z = H - wy * math.sin(q2) + wx * math.cos(q2)

    # Step 3: waist yaw q1; zero yaw points along +y for the Ned.
    x = -radial * math.sin(q1)
    y = radial * math.cos(q1)
    return x, y, z


if __name__ == "__main__":
    example = (-0.7854, 0.3504, 0.3554)
    print(f"Ned FK{example} -> {forward_kinematics(example)}")
