"""Shared Webots code used by all arm controllers (not a controller itself).

WebotsArm commands a set of joint values, waits until the arm has settled
and reads the measured TCP position from the supervisor, for either robot.
The three run_* functions implement the controller workflows:
  run_fk_check            FK precision check against Webots
  run_test_set_evaluation 100-sample test-set evaluation in Webots
  run_target_tracking     network-driven demo following the red sphere

Every world puts the arm under DEF ARM (with supervisor TRUE) and a DEF TCP Pose in
its tcpSlot (Ned) / handSlot (SCARA). Positions are read relative to the ARM frame,
the same frame used by the forward kinematics and the datasets.
"""

import csv
import math
from pathlib import Path
import random
import sys

from controller import Supervisor
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "scripts"))
from mlp import load_model, predict_joints  # noqa: E402
from robot_config import ELBOW_JOINT_INDEX, FK_FUNCTIONS, clamp_to_motor_limits  # noqa: E402

DATASETS_DIR = PROJECT / "datasets"
MODELS_DIR = PROJECT / "models"
RESULTS_DIR = PROJECT / "results"
MODEL_SIZES = ("small", "medium", "large")

# All motors of each robot: the 3 active joints first (network output order), then the
# joints that are held at 0 (SCARA tool yaw, Ned wrist).
MOTOR_NAMES = {
    "scara": ("base_arm_motor", "arm_motor", "shaft_linear_motor", "shaft_rotation_motor"),
    "ned": ("joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6"),
}
# Joint labels used in CSV headers and console output (the SCARA shaft is q4, in metres).
JOINT_LABELS = {
    "scara": ("q1_rad", "q2_rad", "q4_m"),
    "ned": ("q1_rad", "q2_rad", "q3_rad"),
}
# How close each motor must be to its target to count as reached (rad, or m for the shaft).
SETTLE_TOLERANCES = {
    "scara": (0.001, 0.001, 0.0005, 0.001),
    "ned": (0.001, 0.001, 0.001, 0.001, 0.001, 0.001),
}
SETTLED_FOR_MS = 100      # joints reached and TCP still for this long -> settled
STILL_DISTANCE_M = 1e-6   # TCP moved less than this during one time step -> "still"


class WebotsArm:
    """Supervisor-side interface to one arm: command joints, wait to settle, measure the TCP."""

    def __init__(self, robot, velocities=None):
        self.robot_name = robot
        self.supervisor = Supervisor()
        self.timestep = int(self.supervisor.getBasicTimeStep())
        self.arm_node = self.supervisor.getFromDef("ARM")
        self.tcp_node = self.supervisor.getFromDef("TCP")
        if self.arm_node is None or self.tcp_node is None:
            raise RuntimeError("The world needs DEF ARM (supervisor TRUE) and a DEF TCP Pose on the arm.")
        self.motors = [self.supervisor.getDevice(name) for name in MOTOR_NAMES[robot]]
        self.sensors = [motor.getPositionSensor() for motor in self.motors]
        for sensor in self.sensors:
            sensor.enable(self.timestep)
        self.set_velocities(velocities)

    def set_velocities(self, velocities=None):
        """Set one velocity per motor (capped at the motor maximum); None = maximum velocity."""
        for index, motor in enumerate(self.motors):
            max_velocity = motor.getMaxVelocity()
            motor.setVelocity(max_velocity if velocities is None else min(velocities[index], max_velocity))

    def command(self, active_joints):
        """Send the 3 active joints (clamped to the motor limits) and 0 to every fixed joint."""
        active = clamp_to_motor_limits(active_joints, self.robot_name)
        target = active + (0.0,) * (len(self.motors) - len(active))
        for motor, value in zip(self.motors, target):
            motor.setPosition(value)
        return target

    def position_in_arm_frame(self, node):
        """(x, y, z) of a scene node relative to the ARM frame.

        getPose(ARM) returns the 4x4 transform of the node in the ARM frame as a row-major
        list of 16 values; the translation is at indices 3, 7 and 11 (as in tcp_pose.py).
        """
        pose = node.getPose(self.arm_node)
        return pose[3], pose[7], pose[11]

    def measured_tcp(self):
        return self.position_in_arm_frame(self.tcp_node)

    def move_and_measure(self, active_joints, timeout_s=4.0, stall_after_s=1.0, stall_ms=200):
        """Command the joints, wait for the arm to settle and return (measured TCP xyz, settled).

        settled is True when every motor is within tolerance and the TCP has been still for
        SETTLED_FOR_MS. It is False when the TCP stopped moving without the joints reaching
        the target (e.g. the arm is blocked by the floor) or when timeout_s ran out; the
        measured position is still returned in that case.
        """
        target = self.command(active_joints)
        tolerances = SETTLE_TOLERANCES[self.robot_name]
        start = self.supervisor.getTime()
        previous = None
        settled_steps = 0
        still_steps = 0

        while self.supervisor.step(self.timestep) != -1:
            actual = [sensor.getValue() for sensor in self.sensors]
            position = self.measured_tcp()
            reached = all(abs(a - b) <= tol for a, b, tol in zip(actual, target, tolerances))
            still = previous is not None and math.dist(position, previous) <= STILL_DISTANCE_M
            settled_steps = settled_steps + 1 if (reached and still) else 0
            still_steps = still_steps + 1 if still else 0
            elapsed = self.supervisor.getTime() - start

            if settled_steps * self.timestep >= SETTLED_FOR_MS:
                return position, True
            if still_steps * self.timestep >= stall_ms and elapsed >= stall_after_s:
                return position, False
            if elapsed >= timeout_s:
                return position, False
            previous = position

        raise RuntimeError("The simulation stopped before the arm settled.")


# --------------------------------------------------------------------------- Forward kinematics check

def joints_from_args(argv):
    """Return the 3 joint values given as controllerArgs, or None when no arguments are given."""
    if len(argv) == 1:
        return None
    if len(argv) != 4:
        raise SystemExit("controllerArgs must be exactly 3 joint values, e.g. 0.4 0.6 -0.1")
    return tuple(float(value) for value in argv[1:])


def random_poses(robot, sample_limits, count, seed):
    """Uniform random joint vectors inside sample_limits, with the elbow joint strictly positive."""
    rng = random.Random(seed)
    elbow = ELBOW_JOINT_INDEX[robot]
    poses = []
    for _ in range(count):
        poses.append(tuple(
            high * (1.0 - rng.random()) if index == elbow else rng.uniform(low, high)
            for index, (low, high) in enumerate(sample_limits)
        ))
    return poses


def check_pose(arm, joints):
    """Move to one pose and return (FK position, measured position, error in m, settled)."""
    predicted = FK_FUNCTIONS[arm.robot_name](joints)
    measured, settled = arm.move_and_measure(joints, timeout_s=15.0)
    error = math.dist(predicted, measured)
    print(f"Joints {tuple(round(q, 4) for q in joints)}: FK={tuple(round(v, 5) for v in predicted)} "
          f"TCP={tuple(round(v, 5) for v in measured)} error={error * 1000:.3f} mm"
          + ("" if settled else "  (did not settle)"))
    return predicted, measured, error, settled


def run_fk_check(robot, poses, velocities):
    """Compare the analytical FK with the Webots TCP for every pose.

    If the controller is started with 3 joint values as controllerArgs, only that pose is
    checked and nothing is written.
    """
    arm = WebotsArm(robot, velocities)
    single_pose = joints_from_args(sys.argv)
    if single_pose is not None:
        check_pose(arm, single_pose)
        arm.supervisor.simulationSetMode(Supervisor.SIMULATION_MODE_PAUSE)
        return

    RESULTS_DIR.mkdir(exist_ok=True)
    out_path = RESULTS_DIR / f"fk_check_{robot}_fk_precision.csv"
    errors = []
    with out_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow([*JOINT_LABELS[robot], "fk_x_m", "fk_y_m", "fk_z_m",
                         "tcp_x_m", "tcp_y_m", "tcp_z_m", "error_m", "settled"])
        for joints in poses:
            predicted, measured, error, settled = check_pose(arm, joints)
            writer.writerow([*joints, *predicted, *measured, error, settled])
            errors.append(error)

    print(f"{robot.upper()} FK precision over {len(errors)} poses: "
          f"mean {sum(errors) / len(errors) * 1000:.3f} mm, max {max(errors) * 1000:.3f} mm -> {out_path.name}")
    arm.supervisor.simulationSetMode(Supervisor.SIMULATION_MODE_PAUSE)


# --------------------------------------------------------------------------- Webots evaluation

def load_target_positions(csv_path):
    with Path(csv_path).open("r", encoding="utf-8") as stream:
        return [(float(row["x"]), float(row["y"]), float(row["z"])) for row in csv.DictReader(stream)]


def run_test_set_evaluation(robot):
    """Webots evaluation: for each model, send the predicted joints of the first 100 test targets to the
    simulated arm and compare the measured TCP with the target (x, y, z) from the test set.

    Outputs results/webots_ik_{robot}_samples.csv (every sample) and
            results/webots_ik_{robot}_summary.csv (mean and std per model). Quits Webots when done.
    """
    arm = WebotsArm(robot)  # maximum velocity: 3 models x 100 targets
    targets = load_target_positions(DATASETS_DIR / f"{robot}_test_100.csv")
    RESULTS_DIR.mkdir(exist_ok=True)
    summary_rows = []

    with (RESULTS_DIR / f"webots_ik_{robot}_samples.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["model_size", "sample_idx", "true_x_m", "true_y_m", "true_z_m",
                         *(f"pred_{label}" for label in JOINT_LABELS[robot]),
                         "webots_x_m", "webots_y_m", "webots_z_m", "pos_error_m"])
        for size in MODEL_SIZES:
            model = load_model(MODELS_DIR / f"model_{size}.npz")
            errors = []
            for index, xyz_true in enumerate(targets):
                joints = predict_joints(model, robot, xyz_true)
                xyz_webots, _ = arm.move_and_measure(joints)
                error = math.dist(xyz_true, xyz_webots)
                errors.append(error)
                writer.writerow([size, index, *xyz_true, *joints, *xyz_webots, error])

            mean, std = float(np.mean(errors)), float(np.std(errors))
            summary_rows.append([size, robot, len(errors), mean, std])
            print(f"[Webots evaluation {robot.upper():5s} | {size.upper():6s}] mean = {mean * 1000:.3f} mm, std = {std * 1000:.3f} mm")

    with (RESULTS_DIR / f"webots_ik_{robot}_summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["model_size", "robot", "num_samples", "pos_error_mean_m", "pos_error_std_m"])
        writer.writerows(summary_rows)

    arm.supervisor.simulationQuit(0)


# --------------------------------------------------------------------------- Target-tracking demo

def run_target_tracking(robot, velocities, default_model="large", print_every_s=0.5):
    """Follow the red DEF TARGET sphere: every step its position (in the ARM frame) is given to
    the network and the predicted joints are sent to the motors. Move the sphere in the 3D view.

    The model size can be chosen with controllerArgs: small, medium or large.
    """
    model_size = sys.argv[1] if len(sys.argv) > 1 else default_model
    if model_size not in MODEL_SIZES:
        raise SystemExit(f"controllerArgs must be one of {MODEL_SIZES}, got {model_size!r}")
    model = load_model(MODELS_DIR / f"model_{model_size}.npz")

    arm = WebotsArm(robot, velocities)
    target_node = arm.supervisor.getFromDef("TARGET")
    if target_node is None:
        raise RuntimeError("The world needs a DEF TARGET node (the red sphere).")
    forward_kinematics = FK_FUNCTIONS[robot]
    last_print = -math.inf

    while arm.supervisor.step(arm.timestep) != -1:
        target = arm.position_in_arm_frame(target_node)
        joints = clamp_to_motor_limits(predict_joints(model, robot, target), robot)
        arm.command(joints)

        now = arm.supervisor.getTime()
        if now - last_print >= print_every_s:
            fk_error = math.dist(target, forward_kinematics(joints))
            tcp_error = math.dist(target, arm.measured_tcp())
            print(f"[{robot.upper()} NN-IK {model_size}] target=({target[0]:.4f}, {target[1]:.4f}, {target[2]:.4f}) "
                  f"-> joints=({joints[0]:.4f}, {joints[1]:.4f}, {joints[2]:.4f}) | "
                  f"FK error {fk_error * 1000:.2f} mm | Webots TCP error {tcp_error * 1000:.2f} mm")
            last_print = now
