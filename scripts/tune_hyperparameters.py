"""Hyperparameter search on the validation sets (one factor at a time).

The search starts from the settings in train_nn.MODEL_CONFIGS for the chosen dataset
size, with the original 128-128-64 layout (SEARCH_START_LAYERS), so re-running it
reproduces the same table. Each run changes ONE hyperparameter (network layout,
learning rate or batch size) and records the validation results. Only training and validation data are used; the test
sets are never touched. No model files are written.

Usage (from the project root):
    python scripts/tune_hyperparameters.py                # medium dataset (default)
    python scripts/tune_hyperparameters.py --size small
    python scripts/tune_hyperparameters.py --epochs 100   # quicker, shorter runs

Output: results/hyperparameter_search_{size}.csv
"""

import argparse
import csv
import time

from train_nn import (
    MODEL_CONFIGS,
    RESULTS_DIR,
    load_combined_dataset,
    train_network,
    validation_position_error,
)

# Layout the search started from (train_nn.py now uses the best layout found).
SEARCH_START_LAYERS = (128, 128, 64)

# Values tried for each hyperparameter (the baseline value is always included).
SEARCH_SPACE = {
    "hidden_layers": [(32, 32), (64, 64), (128, 128, 64), (256, 256, 128)],
    "lr": [1e-3, 3e-3, 1e-2],
    "batch_size": [32, 64, 128],
}

HEADER = [
    "varied", "hidden_layers", "lr", "batch_size", "epochs",
    "best_epoch", "train_mse_at_best_epoch", "best_val_mse",
    "scara_val_pos_err_mean_mm", "ned_val_pos_err_mean_mm", "training_time_s",
]


def build_runs(baseline):
    """Baseline first, then one run per non-baseline value of each hyperparameter."""
    runs = [("baseline", dict(baseline))]
    for name, values in SEARCH_SPACE.items():
        for value in values:
            if value != baseline[name]:
                runs.append((name, {**baseline, name: value}))
    return runs


def run_experiment(cfg, data):
    """Train one configuration and return its validation metrics as a CSV row."""
    x_train, y_train, x_val, y_val = data
    t0 = time.time()
    weights, biases, best_val_mse, history = train_network(
        x_train, y_train, x_val, y_val,
        hidden_layers=cfg["hidden_layers"],
        epochs=cfg["epochs"],
        batch_size=cfg["batch_size"],
        lr=cfg["lr"],
    )
    # history rows are (epoch, train_mse, val_mse); the saved weights are from the lowest-val_mse epoch
    best_epoch, best_train_mse, _ = min(history, key=lambda row: row[2])
    scara_mean, _ = validation_position_error(weights, biases, x_val, "scara")
    ned_mean, _ = validation_position_error(weights, biases, x_val, "ned")
    return [
        "x".join(str(n) for n in cfg["hidden_layers"]), cfg["lr"], cfg["batch_size"], cfg["epochs"],
        best_epoch, best_train_mse, best_val_mse, scara_mean * 1000, ned_mean * 1000, time.time() - t0,
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--size", choices=sorted(MODEL_CONFIGS), default="medium")
    parser.add_argument("--epochs", type=int, default=None, help="override the number of epochs")
    args = parser.parse_args()

    baseline = {**MODEL_CONFIGS[args.size], "hidden_layers": SEARCH_START_LAYERS}
    if args.epochs is not None:
        baseline["epochs"] = args.epochs

    x_train, y_train = load_combined_dataset(args.size, "train")
    x_val, y_val = load_combined_dataset(args.size, "val")
    data = (x_train, y_train, x_val, y_val)

    rows = []
    for varied, cfg in build_runs(baseline):
        row = [varied, *run_experiment(cfg, data)]
        rows.append(row)
        print(
            f"{varied:13s} layers={row[1]:11s} lr={row[2]:<7g} batch={row[3]:<4d} "
            f"best_epoch={row[5]:<4d} train_mse={row[6]:.6f} val_mse={row[7]:.6f} "
            f"SCARA={row[8]:.2f} mm  Ned={row[9]:.2f} mm  ({row[10]:.1f}s)"
        )

    RESULTS_DIR.mkdir(exist_ok=True)
    out_path = RESULTS_DIR / f"hyperparameter_search_{args.size}.csv"
    with out_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(HEADER)
        writer.writerows(rows)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
