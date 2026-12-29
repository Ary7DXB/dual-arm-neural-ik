"""Run the Webots evaluation of both arms in batch mode and combine the results.

Launches Webots (fast mode, minimised) on worlds/scara_eval.wbt and worlds/ned_eval.wbt.
Their controllers (controllers/scara_eval, controllers/ned_eval) evaluate the small,
medium and large models on the first 100 test targets and quit Webots when finished.
This script then merges the two per-arm summaries into one table.

Requires datasets/{scara,ned}_test_100.csv (written by scripts/evaluate_fk.py).
Webots is found via the PATH, the WEBOTS_HOME variable, or the default install folders.
Alternatively, open the two eval worlds in Webots, press play in each, and then run
    python scripts/evaluate_webots.py --combine-only
to merge the two per-arm summaries.

Output: results/webots_ik_position_errors.csv
"""

import argparse
import csv
import os
from pathlib import Path
import shutil
import subprocess

PROJECT = Path(__file__).resolve().parents[1]
WORLDS_DIR = PROJECT / "worlds"
RESULTS_DIR = PROJECT / "results"
MODEL_SIZES = ("small", "medium", "large")
ROBOTS = ("scara", "ned")


def find_webots_executable():
    """Return the path of the Webots launcher on Linux, macOS or Windows."""
    found = shutil.which("webots")
    if found:
        return found
    candidates = []
    if os.environ.get("WEBOTS_HOME"):
        home = Path(os.environ["WEBOTS_HOME"])
        candidates += [home / "webots", home / "msys64/mingw64/bin/webots.exe", home / "Contents/MacOS/webots"]
    candidates += [
        Path("/usr/local/webots/webots"),                                      # Linux tarball / GRID
        Path("/snap/bin/webots"),                                              # Linux snap
        Path("/Applications/Webots.app/Contents/MacOS/webots"),                # macOS
        Path.home() / "AppData/Local/Programs/Webots/msys64/mingw64/bin/webots.exe",  # Windows (user)
        Path("C:/Program Files/Webots/msys64/mingw64/bin/webots.exe"),         # Windows (all users)
    ]
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    raise FileNotFoundError(
        "Webots was not found. Add it to PATH or set WEBOTS_HOME, or open "
        "worlds/scara_eval.wbt and worlds/ned_eval.wbt in Webots and press play."
    )


def run_world(webots, world_path):
    """Run one world in fast batch mode; returns when its controller quits Webots."""
    print(f"=== Running {world_path.name} (100 targets x 3 models) ===")
    subprocess.run(
        [webots, "--batch", "--mode=fast", "--minimize", "--stdout", "--stderr", str(world_path)],
        check=True,
    )


def read_summary(robot):
    """Read results/webots_ik_{robot}_summary.csv as {model_size: row}."""
    with (RESULTS_DIR / f"webots_ik_{robot}_summary.csv").open("r", encoding="utf-8") as stream:
        return {row["model_size"]: row for row in csv.DictReader(stream)}


def combine_summaries():
    """Write results/webots_ik_position_errors.csv with 6 rows (3 models x 2 arms)."""
    summaries = {robot: read_summary(robot) for robot in ROBOTS}
    out_path = RESULTS_DIR / "webots_ik_position_errors.csv"
    columns = ["model_size", "robot", "num_samples", "pos_error_mean_m", "pos_error_std_m"]
    with out_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        for size in MODEL_SIZES:
            for robot in ROBOTS:
                writer.writerow([summaries[robot][size][column] for column in columns])
    print(f"Saved {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Webots evaluation: run the Webots evaluation and combine the results.")
    parser.add_argument("--combine-only", action="store_true",
                        help="skip Webots and only merge existing results/webots_ik_*_summary.csv files")
    args = parser.parse_args()

    if not args.combine_only:
        webots = find_webots_executable()
        for robot in ROBOTS:
            run_world(webots, WORLDS_DIR / f"{robot}_eval.wbt")
    combine_summaries()


if __name__ == "__main__":
    main()
