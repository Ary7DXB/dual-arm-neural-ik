"""The shared multi-layer perceptron (inference, saving and loading) - pure numpy.

Architecture: input [is_scara, is_ned, x, y, z] -> ReLU hidden layers -> linear output
of 3 normalised joint values, clipped to [-1, 1] at inference time.
Training lives in train_nn.py; this module is also imported by the evaluation
scripts and the Webots controllers, so it has no training code.
"""

from pathlib import Path

import numpy as np

from robot_config import ROBOT_FLAGS, denormalise_joints


def forward_pass(x, weights, biases):
    """Run the network on a batch of inputs and return normalised joints clipped to [-1, 1]."""
    h = np.asarray(x, dtype=np.float64)
    for w, b in zip(weights[:-1], biases[:-1]):
        h = np.maximum(0.0, h @ w + b)  # ReLU hidden layer
    out = h @ weights[-1] + biases[-1]  # linear output layer
    return np.clip(out, -1.0, 1.0)


def make_input(robot, xyz):
    """Build the 5-D network input [is_scara, is_ned, x, y, z] for one target position."""
    return [*ROBOT_FLAGS[robot], float(xyz[0]), float(xyz[1]), float(xyz[2])]


def predict_joints(model, robot, xyz):
    """Predict physical joint values for `robot` ('scara' or 'ned') to reach target (x, y, z).

    Returns (rad, rad, rad) for Ned and (rad, rad, m) for SCARA (q1, q2, q4).
    """
    x_in = np.asarray([make_input(robot, xyz)], dtype=np.float64)
    q_norm = forward_pass(x_in, model["weights"], model["biases"])[0]
    return denormalise_joints(q_norm, robot)


def save_model(path, weights, biases):
    """Save weights and biases to a portable .npz file (W_i, b_i per layer)."""
    arrays = {"num_layers": np.array(len(weights))}
    for i, (w, b) in enumerate(zip(weights, biases)):
        arrays[f"W_{i}"] = w
        arrays[f"b_{i}"] = b
    np.savez(path, **arrays)


def load_model(path):
    """Load a model saved by save_model as {'weights': [...], 'biases': [...]}."""
    with np.load(Path(path)) as data:
        num_layers = int(data["num_layers"])
        weights = [data[f"W_{i}"] for i in range(num_layers)]
        biases = [data[f"b_{i}"] for i in range(num_layers)]
    return {"weights": weights, "biases": biases}
