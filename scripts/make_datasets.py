"""Generate the nested training / validation sets and the test set for both arms.

For each arm (SCARA and Ned, each with its own seeded RNG):
  1. Sample joint values uniformly inside JOINT_LIMITS. The elbow joint is sampled from
     (0, q_max] only (elbow-up), so every (x, y, z) has a single joint solution.
  2. Compute the TCP position with the analytical forward kinematics.
  3. Skip any sample whose (x, y, z) was already generated (no duplicate positions).
  4. Normalise the joints to [-1, 1] (see robot_config.normalise_joints).
  5. Draw a 20,000-sample pool, shuffle it and split it 80/20 into 16,000 train and
     4,000 validation samples. The small / medium / large sets are prefixes of these
     splits, so small is a subset of medium and medium is a subset of large:
         small  =  1,000 samples ->   800 train /   200 val
         medium =  5,000 samples -> 4,000 train / 1,000 val
         large  = 20,000 samples -> 16,000 train / 4,000 val
  6. Draw 1,000 further samples as the test set. Because positions already in the pool
     are skipped, no test position appears in any training or validation set.

Output: datasets/{arm}_{size}_{train,val}.csv and datasets/{arm}_test.csv
        with columns q1n, q2n, q3n (normalised joints) and x, y, z (metres).
Random seed: random.Random(42) per arm.
"""

import csv
from pathlib import Path
import random

from robot_config import ELBOW_JOINT_INDEX, FK_FUNCTIONS, JOINT_LIMITS, ROBOTS, normalise_joints

SEED = 42
POOL_SIZE = 20000
TEST_SIZE = 1000
TRAIN_FRACTION_NUMERATOR, TRAIN_FRACTION_DENOMINATOR = 4, 5  # 80 / 20 split
SIZES = (("small", 1000), ("medium", 5000), ("large", 20000))
HEADER = ("q1n", "q2n", "q3n", "x", "y", "z")
DATASETS_DIR = Path(__file__).resolve().parents[1] / "datasets"


def sample_joints(rng, robot):
    """Draw one random joint vector inside the joint limits (elbow strictly positive)."""
    joints = []
    for index, (low, high) in enumerate(JOINT_LIMITS[robot]):
        if index == ELBOW_JOINT_INDEX[robot]:
            # rng.random() is in [0, 1), so this is in (0, high]: the elbow is never 0 or negative.
            joints.append(high * (1.0 - rng.random()))
        else:
            joints.append(rng.uniform(low, high))
    return tuple(joints)


def sample_unique(rng, robot, count, seen_positions):
    """Return `count` rows (q1n, q2n, q3n, x, y, z) whose positions are not in `seen_positions`."""
    forward_kinematics = FK_FUNCTIONS[robot]
    rows = []
    while len(rows) < count:
        joints = sample_joints(rng, robot)
        xyz = forward_kinematics(joints)
        if xyz in seen_positions:
            continue
        seen_positions.add(xyz)
        rows.append((*normalise_joints(joints, robot), *xyz))
    return rows


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(HEADER)
        writer.writerows(rows)


def make_arm_datasets(robot):
    """Generate and save all nested train/val sets and the test set for one arm."""
    rng = random.Random(SEED)
    seen_positions = set()

    pool = sample_unique(rng, robot, POOL_SIZE, seen_positions)
    rng.shuffle(pool)
    split = POOL_SIZE * TRAIN_FRACTION_NUMERATOR // TRAIN_FRACTION_DENOMINATOR
    train, validation = pool[:split], pool[split:]
    test = sample_unique(rng, robot, TEST_SIZE, seen_positions)

    for name, size in SIZES:
        n_train = size * TRAIN_FRACTION_NUMERATOR // TRAIN_FRACTION_DENOMINATOR
        save_csv(DATASETS_DIR / f"{robot}_{name}_train.csv", train[:n_train])
        save_csv(DATASETS_DIR / f"{robot}_{name}_val.csv", validation[:size - n_train])
        print(f"{robot}: {name:6s} -> {n_train} train / {size - n_train} val")
    save_csv(DATASETS_DIR / f"{robot}_test.csv", test)
    print(f"{robot}: test   -> {len(test)} samples")


def main():
    DATASETS_DIR.mkdir(exist_ok=True)
    for robot in ROBOTS:
        make_arm_datasets(robot)


if __name__ == "__main__":
    main()
