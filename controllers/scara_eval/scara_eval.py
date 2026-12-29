"""SCARA: evaluate the small, medium and large models in Webots.

World: worlds/scara_eval.wbt (run by scripts/evaluate_webots.py, or open it and press play).
For the first 100 test targets (datasets/scara_test_100.csv) the predicted joints are sent to
the simulated arm and the measured TCP is compared with the target position.
Writes results/webots_ik_scara_samples.csv and results/webots_ik_scara_summary.csv, then quits Webots.
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from webots_arm import run_test_set_evaluation  # noqa: E402

if __name__ == "__main__":
    run_test_set_evaluation("scara")
