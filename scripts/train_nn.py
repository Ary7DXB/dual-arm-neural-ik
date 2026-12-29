"""Train the shared neural network (one model for both arms), pure numpy.

For each size (small, medium, large) the Ned and SCARA training sets are combined into
one training set (and likewise for validation). Inputs are [is_scara, is_ned, x, y, z],
targets are the normalised joints (q1n, q2n, q3n) from the dataset CSVs.

Training: MSE loss, mini-batch Adam, cosine learning-rate decay, He initialisation.
After every epoch the validation MSE is computed; the weights with the lowest
validation MSE are kept (the test sets are never used here).

Outputs:
  models/model_{small,medium,large}.npz
  results/training_history_{size}.csv   (epoch, train_mse, val_mse)
  results/training_summary.csv          (best val MSE and validation TCP error per arm)
Random seed: numpy.random.default_rng(42) (weight initialisation and batch shuffling).
"""

import csv
import math
from pathlib import Path
import time

import numpy as np

from mlp import forward_pass, save_model
from robot_config import FK_FUNCTIONS, ROBOT_FLAGS, denormalise_joints

PROJECT = Path(__file__).resolve().parents[1]
DATASETS_DIR = PROJECT / "datasets"
MODELS_DIR = PROJECT / "models"
RESULTS_DIR = PROJECT / "results"
SEED = 42

# Final hyperparameters per dataset size, chosen with the validation sets
# (see tune_hyperparameters.py, which started from a 128-128-64 layout).
MODEL_CONFIGS = {
    "small": {"hidden_layers": (256, 256, 128), "epochs": 350, "batch_size": 32, "lr": 3e-3},
    "medium": {"hidden_layers": (256, 256, 128), "epochs": 350, "batch_size": 64, "lr": 3e-3},
    "large": {"hidden_layers": (256, 256, 128), "epochs": 300, "batch_size": 128, "lr": 3e-3},
}

# Adam constants.
BETA1, BETA2, EPSILON = 0.9, 0.999, 1e-8


# --------------------------------------------------------------------------- data

def load_arm_csv(csv_path, robot):
    """Load one arm's CSV as inputs [is_scara, is_ned, x, y, z] and targets [q1n, q2n, q3n]."""
    flag = ROBOT_FLAGS[robot]
    inputs, targets = [], []
    with Path(csv_path).open("r", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            inputs.append([*flag, float(row["x"]), float(row["y"]), float(row["z"])])
            targets.append([float(row["q1n"]), float(row["q2n"]), float(row["q3n"])])
    return np.asarray(inputs, dtype=np.float64), np.asarray(targets, dtype=np.float64)


def load_combined_dataset(size, split, datasets_dir=DATASETS_DIR):
    """Stack the SCARA and Ned data of one size ('small'/'medium'/'large') and split ('train'/'val')."""
    x_scara, y_scara = load_arm_csv(datasets_dir / f"scara_{size}_{split}.csv", "scara")
    x_ned, y_ned = load_arm_csv(datasets_dir / f"ned_{size}_{split}.csv", "ned")
    return np.vstack((x_scara, x_ned)), np.vstack((y_scara, y_ned))


# --------------------------------------------------------------------------- network training

def init_parameters(layer_dims, rng):
    """He-normal weights (suited to ReLU) and zero biases for each layer."""
    weights = [
        rng.normal(0.0, math.sqrt(2.0 / layer_dims[i]), size=(layer_dims[i], layer_dims[i + 1]))
        for i in range(len(layer_dims) - 1)
    ]
    biases = [np.zeros((1, layer_dims[i + 1]), dtype=np.float64) for i in range(len(layer_dims) - 1)]
    return weights, biases


def forward_with_cache(xb, weights, biases):
    """Forward pass that keeps the activations needed for backpropagation (no output clipping)."""
    activations = [xb]
    pre_activations = []
    h = xb
    for i in range(len(weights) - 1):
        z = h @ weights[i] + biases[i]
        pre_activations.append(z)
        h = np.maximum(0.0, z)
        activations.append(h)
    pred = h @ weights[-1] + biases[-1]
    return pred, activations, pre_activations


def backpropagate(pred, yb, weights, activations, pre_activations):
    """Gradients of the MSE loss with respect to every weight matrix and bias vector."""
    grad = (2.0 / len(yb)) * (pred - yb)  # d(MSE)/d(pred)
    grad_w = [None] * len(weights)
    grad_b = [None] * len(weights)
    for i in range(len(weights) - 1, -1, -1):
        grad_w[i] = activations[i].T @ grad
        grad_b[i] = grad.sum(axis=0, keepdims=True)
        if i > 0:
            # Propagate through layer i and the ReLU of the previous layer.
            grad = (grad @ weights[i].T) * (pre_activations[i - 1] > 0.0)
    return grad_w, grad_b


class Adam:
    """Adam optimiser with bias-corrected first and second moment estimates."""

    def __init__(self, weights, biases):
        self.m_w = [np.zeros_like(w) for w in weights]
        self.v_w = [np.zeros_like(w) for w in weights]
        self.m_b = [np.zeros_like(b) for b in biases]
        self.v_b = [np.zeros_like(b) for b in biases]
        self.step_count = 0

    def step(self, weights, biases, grad_w, grad_b, lr):
        """Update weights and biases in place."""
        self.step_count += 1
        bias_corr1 = 1.0 - BETA1**self.step_count
        bias_corr2 = 1.0 - BETA2**self.step_count
        for i in range(len(weights) - 1, -1, -1):
            self.m_w[i] = 0.9 * self.m_w[i] + 0.1 * grad_w[i]
            self.v_w[i] = 0.999 * self.v_w[i] + 0.001 * (grad_w[i] * grad_w[i])
            self.m_b[i] = 0.9 * self.m_b[i] + 0.1 * grad_b[i]
            self.v_b[i] = 0.999 * self.v_b[i] + 0.001 * (grad_b[i] * grad_b[i])
            weights[i] -= lr * (self.m_w[i] / bias_corr1) / (np.sqrt(self.v_w[i] / bias_corr2) + EPSILON)
            biases[i] -= lr * (self.m_b[i] / bias_corr1) / (np.sqrt(self.v_b[i] / bias_corr2) + EPSILON)


def cosine_lr(base_lr, epoch, epochs):
    """Cosine decay from base_lr (epoch 1) towards 0 (last epoch)."""
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * (epoch - 1) / epochs))


def train_network(x_train, y_train, x_val, y_val, hidden_layers, epochs, batch_size, lr, seed=SEED):
    """Train an MLP and return (best_weights, best_biases, best_val_mse, history).

    history is a list of (epoch, train_mse, val_mse). The returned weights are those of
    the epoch with the lowest validation MSE.
    """
    rng = np.random.default_rng(seed)
    layer_dims = [x_train.shape[1], *hidden_layers, y_train.shape[1]]
    weights, biases = init_parameters(layer_dims, rng)
    optimiser = Adam(weights, biases)

    best_val_mse = float("inf")
    best_weights, best_biases = None, None
    history = []

    for epoch in range(1, epochs + 1):
        perm = rng.permutation(len(x_train))
        current_lr = cosine_lr(lr, epoch, epochs)

        for start in range(0, len(x_train), batch_size):
            batch_idx = perm[start : start + batch_size]
            xb, yb = x_train[batch_idx], y_train[batch_idx]
            pred, activations, pre_activations = forward_with_cache(xb, weights, biases)
            grad_w, grad_b = backpropagate(pred, yb, weights, activations, pre_activations)
            optimiser.step(weights, biases, grad_w, grad_b, current_lr)

        train_mse = float(np.mean((forward_pass(x_train, weights, biases) - y_train) ** 2))
        val_mse = float(np.mean((forward_pass(x_val, weights, biases) - y_val) ** 2))
        history.append((epoch, train_mse, val_mse))

        if val_mse < best_val_mse:
            best_val_mse = val_mse
            best_weights = [w.copy() for w in weights]
            best_biases = [b.copy() for b in biases]

    return best_weights, best_biases, best_val_mse, history


# --------------------------------------------------------------------------- validation metric

def validation_position_error(weights, biases, x_val, robot):
    """Mean and std (m) of the TCP error on one arm's validation samples: |FK(predicted joints) - target|."""
    flag_index = 0 if robot == "scara" else 1
    mask = x_val[:, flag_index] == 1.0
    xyz_true = x_val[mask, 2:]
    q_norm_pred = forward_pass(x_val[mask], weights, biases)
    forward_kinematics = FK_FUNCTIONS[robot]

    errors = [
        math.dist(target_xyz, forward_kinematics(denormalise_joints(qn, robot)))
        for target_xyz, qn in zip(xyz_true, q_norm_pred)
    ]
    return float(np.mean(errors)), float(np.std(errors))


# --------------------------------------------------------------------------- main

def write_history(path, history):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["epoch", "train_mse", "val_mse"])
        writer.writerows(history)


SUMMARY_HEADER = [
    "model_size",
    "combined_train_samples",
    "combined_val_samples",
    "best_val_mse",
    "scara_val_pos_err_mean_m",
    "scara_val_pos_err_std_m",
    "ned_val_pos_err_mean_m",
    "ned_val_pos_err_std_m",
    "training_time_s",
]


def main():
    MODELS_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)
    summary_rows = []

    for size, cfg in MODEL_CONFIGS.items():
        t0 = time.time()
        x_train, y_train = load_combined_dataset(size, "train")
        x_val, y_val = load_combined_dataset(size, "val")

        weights, biases, best_val_mse, history = train_network(
            x_train, y_train, x_val, y_val,
            hidden_layers=cfg["hidden_layers"],
            epochs=cfg["epochs"],
            batch_size=cfg["batch_size"],
            lr=cfg["lr"],
        )

        model_path = MODELS_DIR / f"model_{size}.npz"
        save_model(model_path, weights, biases)
        write_history(RESULTS_DIR / f"training_history_{size}.csv", history)

        scara_mean, scara_std = validation_position_error(weights, biases, x_val, "scara")
        ned_mean, ned_std = validation_position_error(weights, biases, x_val, "ned")
        elapsed = time.time() - t0
        summary_rows.append([
            size, len(x_train), len(x_val), best_val_mse,
            scara_mean, scara_std, ned_mean, ned_std, elapsed,
        ])
        print(
            f"[{size.upper():6s}] train={len(x_train):5d}, val={len(x_val):4d} | "
            f"val_mse={best_val_mse:.6f} | "
            f"SCARA val pos error={scara_mean * 1000:.2f} +/- {scara_std * 1000:.2f} mm | "
            f"Ned val pos error={ned_mean * 1000:.2f} +/- {ned_std * 1000:.2f} mm "
            f"({elapsed:.1f}s) -> saved {model_path.name}"
        )

    with (RESULTS_DIR / "training_summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(SUMMARY_HEADER)
        writer.writerows(summary_rows)


if __name__ == "__main__":
    main()
