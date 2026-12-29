"""Offline regression checks for the kinematics, datasets and saved checkpoints."""

import csv
import math
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate_fk import evaluate_model_on_arm, load_test_samples
from mlp import load_model, make_input, predict_joints
from robot_config import FK_FUNCTIONS, JOINT_LIMITS, ROBOTS, denormalise_joints, normalise_joints

SIZES = ("small", "medium", "large")


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


class PipelineTests(unittest.TestCase):
    def test_robot_identifier(self):
        self.assertEqual(make_input("scara", (1, 2, 3)), [1.0, 0.0, 1.0, 2.0, 3.0])
        self.assertEqual(make_input("ned", (1, 2, 3)), [0.0, 1.0, 1.0, 2.0, 3.0])

    def test_joint_normalisation_round_trip(self):
        for robot in ROBOTS:
            for fraction in (0.0, 0.25, 0.5, 1.0):
                joints = tuple(lo + fraction * (hi - lo) for lo, hi in JOINT_LIMITS[robot])
                mapped = normalise_joints(joints, robot)
                np.testing.assert_allclose(mapped, [2 * fraction - 1] * 3, atol=1e-12)
                np.testing.assert_allclose(denormalise_joints(mapped, robot), joints, atol=1e-12)

    def test_scara_vertical_motion_is_independent(self):
        x1, y1, z1 = FK_FUNCTIONS["scara"]((0.4, 0.6, -0.1))
        x2, y2, z2 = FK_FUNCTIONS["scara"]((0.4, 0.6, -0.15))
        np.testing.assert_allclose((x1, y1), (x2, y2), atol=1e-12)
        self.assertAlmostEqual(z2 - z1, -0.05)

    def test_saved_checkpoints_have_expected_shapes(self):
        for size in SIZES:
            model = load_model(ROOT / "models" / f"model_{size}.npz")
            self.assertEqual([w.shape for w in model["weights"]],
                             [(5, 256), (256, 256), (256, 128), (128, 3)])
            self.assertEqual([b.shape for b in model["biases"]],
                             [(1, 256), (1, 256), (1, 128), (1, 3)])
            self.assertTrue(all(np.isfinite(a).all() for a in model["weights"] + model["biases"]))

    def test_predictions_respect_sampling_ranges(self):
        for robot in ROBOTS:
            joints = tuple((lo + hi) / 2 for lo, hi in JOINT_LIMITS[robot])
            target = FK_FUNCTIONS[robot](joints)
            for size in SIZES:
                model = load_model(ROOT / "models" / f"model_{size}.npz")
                prediction = predict_joints(model, robot, target)
                for value, (lo, hi) in zip(prediction, JOINT_LIMITS[robot]):
                    self.assertTrue(math.isfinite(value))
                    self.assertGreaterEqual(value, lo - 1e-12)
                    self.assertLessEqual(value, hi + 1e-12)

    def test_dataset_sizes_nesting_and_no_test_leakage(self):
        for robot in ROBOTS:
            datasets = {}
            for split, counts in (("train", (800, 4000, 16000)), ("val", (200, 1000, 4000))):
                sets = [read_rows(ROOT / "datasets" / f"{robot}_{size}_{split}.csv") for size in SIZES]
                self.assertEqual([len(rows) for rows in sets], list(counts))
                self.assertEqual(sets[0], sets[1][:len(sets[0])])
                self.assertEqual(sets[1], sets[2][:len(sets[1])])
                datasets[split] = sets[2]
            test = read_rows(ROOT / "datasets" / f"{robot}_test.csv")
            subset = read_rows(ROOT / "datasets" / f"{robot}_test_100.csv")
            self.assertEqual(len(test), 1000)
            self.assertEqual(subset, test[:100])
            groups = [{tuple(r[k] for k in ("x", "y", "z")) for r in rows}
                      for rows in (datasets["train"], datasets["val"], test)]
            self.assertTrue(groups[0].isdisjoint(groups[1]))
            self.assertTrue(groups[0].isdisjoint(groups[2]))
            self.assertTrue(groups[1].isdisjoint(groups[2]))

    def test_analytical_results_reproduce_archived_metrics(self):
        rows = read_rows(ROOT / "results" / "analytical_ik_position_errors.csv")
        self.assertEqual(len(rows), 6)
        for row in rows:
            robot, size = row["robot"], row["model_size"]
            model = load_model(ROOT / "models" / f"model_{size}.npz")
            samples = load_test_samples(ROOT / "datasets" / f"{robot}_test.csv", robot)
            computed = evaluate_model_on_arm(model, robot, samples)
            for key, column in (("pos_mean", "pos_error_mean_m"), ("pos_std", "pos_error_std_m"),
                                ("pos_100_mean", "pos_error_first100_mean_m"),
                                ("pos_100_std", "pos_error_first100_std_m")):
                self.assertAlmostEqual(computed[key], float(row[column]), places=9)

    def test_simulator_summaries_match_archived_samples(self):
        for robot in ROBOTS:
            samples = read_rows(ROOT / "results" / f"webots_ik_{robot}_samples.csv")
            summary = read_rows(ROOT / "results" / "webots_ik_position_errors.csv")
            for size in SIZES:
                errors = [float(r["pos_error_m"]) for r in samples if r["model_size"] == size]
                row = next(r for r in summary if r["model_size"] == size and r["robot"] == robot)
                self.assertEqual(len(errors), 100)
                self.assertEqual(int(row["num_samples"]), 100)
                self.assertAlmostEqual(float(np.mean(errors)), float(row["pos_error_mean_m"]), places=9)
                self.assertAlmostEqual(float(np.std(errors)), float(row["pos_error_std_m"]), places=9)


if __name__ == "__main__":
    unittest.main()
