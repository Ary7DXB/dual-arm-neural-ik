"""Shared robot definitions used by every script and Webots controller.

Keeping these in one place guarantees that dataset generation, training, evaluation
and the Webots controllers all use the same joint limits and the same
normalisation / de-normalisation.

Robot-specific differences between Ned and SCARA:
  - Ned:   3 revolute joints (joint_1, joint_2, joint_3), all in radians.
           Wrist joints joint_4..joint_6 are held at 0.
  - SCARA: 2 revolute joints (base_arm_motor, arm_motor) in radians and
           1 prismatic joint (shaft_linear_motor) in metres.
           shaft_rotation_motor (tool yaw) is held at 0.
  - The network always outputs three normalised values (q1n, q2n, q3n). The third
    one means joint_3 for Ned but shaft_linear_motor (variable q4) for SCARA.
"""

from ned_fk import forward_kinematics as ned_fk
from scara_fk import forward_kinematics as scara_fk

ROBOTS = ("scara", "ned")

# One-hot robot identifier. Network input = [is_scara, is_ned, x, y, z].
ROBOT_FLAGS = {
    "scara": (1.0, 0.0),
    "ned": (0.0, 1.0),
}

# Active joints per robot (Webots motor name, joint type), in network output order.
ACTIVE_JOINTS = {
    "scara": (
        ("base_arm_motor", "revolute"),
        ("arm_motor", "revolute"),
        ("shaft_linear_motor", "prismatic"),
    ),
    "ned": (
        ("joint_1", "revolute"),
        ("joint_2", "revolute"),
        ("joint_3", "revolute"),
    ),
}

# Joint ranges used for sampling, normalisation and de-normalisation (q_min, q_max).
# The elbow joint (SCARA arm_motor, Ned joint_3) is restricted to positive values
# (elbow-up) so that every (x, y, z) has exactly one joint solution.
JOINT_LIMITS = {
    "scara": ((-0.73, 0.73), (0.0, 0.83), (-0.2, 0.0)),
    "ned": ((-2.8, 2.8), (-0.8, 0.8), (0.0, 1.3)),
}

# Index of the elbow joint inside the active-joint vector.
ELBOW_JOINT_INDEX = {
    "scara": 1,
    "ned": 2,
}

# Full Webots motor limits of the active joints. Commands are clamped to these before
# they are sent to a motor (the elbow may physically go negative, the data never does).
MOTOR_LIMITS = {
    "scara": ((-0.73, 0.73), (-0.83, 0.83), (-0.2, 0.0)),
    "ned": ((-2.8, 2.8), (-0.8, 0.8), (-1.5, 1.3)),
}

FK_FUNCTIONS = {
    "scara": scara_fk,
    "ned": ned_fk,
}


def normalise_joints(joints, robot):
    """Map physical joint values to [-1, 1]:  q_norm = 2 (q - q_min) / (q_max - q_min) - 1."""
    return tuple(
        2.0 * (q - low) / (high - low) - 1.0
        for q, (low, high) in zip(joints, JOINT_LIMITS[robot])
    )


def denormalise_joints(q_norm, robot):
    """Map normalised values back to physical units:  q = q_min + (q_norm + 1) / 2 (q_max - q_min).

    Returns radians for revolute joints and metres for the SCARA shaft.
    """
    return tuple(
        low + ((qn + 1.0) / 2.0) * (high - low)
        for qn, (low, high) in zip(q_norm, JOINT_LIMITS[robot])
    )


def clamp_to_motor_limits(joints, robot):
    """Clamp physical joint commands to the Webots motor limits of the given robot."""
    return tuple(
        max(low, min(high, q))
        for q, (low, high) in zip(joints, MOTOR_LIMITS[robot])
    )
