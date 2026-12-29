"""Evaluate the 3 trained models on the test sets using analytical FK (no simulator).

For every test sample of every arm and every model (small, medium, large):
  1. give the target (x, y, z)_true to the network,
  2. de-normalise its output to predicted joints (theta_pred / d_pred),
  3. apply the forward kinematics model to get (x, y, z)_pred,
  4. compute the errors below.

Metrics (mean and standard deviation over the 1,000 test samples):
  - Position error: Euclidean distance |(x, y, z)_pred - (x, y, z)_true| in metres.
  - Revolute joint error: wrapped difference atan2(sin(t_true - t_pred), cos(t_true - t_pred)) in rad.
  - Prismatic joint error (SCARA shaft): (d_true - d_pred)^2 in m^2.
  The absolute joint error (rad, or m for the shaft) is reported as well.
This gives 6 position-error sets (3 models x 2 arms) and 18 joint-error sets (x 3 joints).

The script also writes the reduced simulator test sets (the first 100 test samples per arm).

Outputs:
  results/analytical_ik_position_errors.csv
  results/analytical_ik_joint_errors.csv
  datasets/{scara,ned}_test_100.csv
"""

import csv
import math
from pathlib import Path

import numpy as np

from mlp import load_model, predict_joints
from robot_config import ACTIVE_JOINTS, FK_FUNCTIONS, ROBOTS, denormalise_joints

PROJECT = Path(__file__).resolve().parents[1]
DATASETS_DIR = PROJECT / "datasets"
MODELS_DIR = PROJECT / "models"
RESULTS_DIR = PROJECT / "results"
MODEL_SIZES = ("small", "medium", "large")
REDUCED_TEST_SIZE = 100


def wrapped_angle_diff(theta_true, theta_pred):
    """Revolute joint error wrapped to (-pi, pi]: atan2(sin(true - pred), cos(true - pred))."""
    diff = theta_true - theta_pred
    return math.atan2(math.sin(diff), math.cos(diff))


def prismatic_error(d_true, d_pred):
    """Prismatic joint error: squared difference (d_true - d_pred)^2."""
    return (d_true - d_pred) ** 2


def load_test_samples(csv_path, robot):
    """Return a list of (true physical joints, true (x, y, z)) from a test CSV."""
    samples = []
    with Path(csv_path).open("r", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            q_true = denormalise_joints((float(row["q1n"]), float(row["q2n"]), float(row["q3n"])), robot)
            xyz_true = (float(row["x"]), float(row["y"]), float(row["z"]))
            samples.append((q_true, xyz_true))
    return samples


def create_reduced_test_sets(count=REDUCED_TEST_SIZE):
    """Write {robot}_test_100.csv containing the first `count` rows of each test set."""
    for robot in ROBOTS:
        with (DATASETS_DIR / f"{robot}_test.csv").open("r", encoding="utf-8") as infile:
            rows = list(csv.reader(infile))
        with (DATASETS_DIR / f"{robot}_test_{count}.csv").open("w", newline="", encoding="utf-8") as outfile:
            writer = csv.writer(outfile)
            writer.writerow(rows[0])
            writer.writerows(rows[1 : count + 1])


def joint_error(q_true, q_pred, joint_type):
    """Return (joint error metric, absolute error) for one joint."""
    if joint_type == "revolute":
        err = wrapped_angle_diff(q_true, q_pred)
        return err, abs(err)
    return prismatic_error(q_true, q_pred), abs(q_true - q_pred)


def evaluate_model_on_arm(model, robot, samples):
    """Return mean/std of the position error and of every joint error for one model and arm."""
    forward_kinematics = FK_FUNCTIONS[robot]
    joint_types = [joint_type for _, joint_type in ACTIVE_JOINTS[robot]]

    pos_errors = []
    joint_errors = [[], [], []]
    joint_abs_errors = [[], [], []]

    for q_true, xyz_true in samples:
        q_pred = predict_joints(model, robot, xyz_true)
        pos_errors.append(math.dist(xyz_true, forward_kinematics(q_pred)))
        for idx, joint_type in enumerate(joint_types):
            err, abs_err = joint_error(q_true[idx], q_pred[idx], joint_type)
            joint_errors[idx].append(err)
            joint_abs_errors[idx].append(abs_err)

    return {
        "pos_mean": float(np.mean(pos_errors)),
        "pos_std": float(np.std(pos_errors)),
        # Same statistic on the first 100 samples = the simulator evaluation subset, for a like-for-like comparison.
        "pos_100_mean": float(np.mean(pos_errors[:REDUCED_TEST_SIZE])),
        "pos_100_std": float(np.std(pos_errors[:REDUCED_TEST_SIZE])),
        "joint_means": [float(np.mean(je)) for je in joint_errors],
        "joint_stds": [float(np.std(je)) for je in joint_errors],
        "joint_abs_means": [float(np.mean(je)) for je in joint_abs_errors],
        "joint_abs_stds": [float(np.std(je)) for je in joint_abs_errors],
    }


def write_csv(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    create_reduced_test_sets()

    pos_rows, joint_rows = [], []
    print("=== ANALYTICAL FORWARD KINEMATICS EVALUATION (1,000 test samples per arm) ===")
    for size in MODEL_SIZES:
        model = load_model(MODELS_DIR / f"model_{size}.npz")
        for robot in ROBOTS:
            samples = load_test_samples(DATASETS_DIR / f"{robot}_test.csv", robot)
            stats = evaluate_model_on_arm(model, robot, samples)
            pos_rows.append([
                size, robot, len(samples),
                stats["pos_mean"], stats["pos_std"], stats["pos_100_mean"], stats["pos_100_std"],
            ])
            print(
                f"\nModel: {size.upper():6s} | Robot: {robot.upper():5s} | "
                f"Position Error: mean = {stats['pos_mean'] * 1000:.3f} mm, std = {stats['pos_std'] * 1000:.3f} mm"
            )
            for idx, (motor_name, joint_type) in enumerate(ACTIVE_JOINTS[robot]):
                unit = "rad" if joint_type == "revolute" else "m^2 (abs in m)"
                joint_rows.append([
                    size, robot, f"q{idx + 1}", motor_name, joint_type,
                    stats["joint_means"][idx], stats["joint_stds"][idx],
                    stats["joint_abs_means"][idx], stats["joint_abs_stds"][idx],
                ])
                print(
                    f"  Joint q{idx + 1} ({motor_name:19s}, {joint_type:9s}): "
                    f"mean = {stats['joint_means'][idx]:+.6f}, std = {stats['joint_stds'][idx]:.6f} "
                    f"| abs_mean = {stats['joint_abs_means'][idx]:.6f}, "
                    f"abs_std = {stats['joint_abs_stds'][idx]:.6f} [{unit}]"
                )

    write_csv(
        RESULTS_DIR / "analytical_ik_position_errors.csv",
        ["model_size", "robot", "num_samples", "pos_error_mean_m", "pos_error_std_m",
         "pos_error_first100_mean_m", "pos_error_first100_std_m"],
        pos_rows,
    )
    write_csv(
        RESULTS_DIR / "analytical_ik_joint_errors.csv",
        ["model_size", "robot", "joint_var", "motor_name", "joint_type",
         "error_mean", "error_std", "abs_error_mean", "abs_error_std"],
        joint_rows,
    )


if __name__ == "__main__":
    main()
