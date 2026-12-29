# Technical Design | Dual-Arm Neural Inverse Kinematics

## 1. Research question

Can a shared, robot-conditioned regression network approximate position-only inverse kinematics for two different manipulators, and how does its error change with the amount of training data?

The system treats robot identity as an explicit model input so the two robots share a learned function while retaining independent analytical geometry, physical units and motor constraints. It compares prediction error in an analytical environment with measured TCP error in a physics simulator.

## 2. Forward kinematics and representation

The [robot configuration module](../scripts/robot_config.py) centralises model flags, active joint names, joint limits, motor limits and the robot-specific FK functions.

### Epson SCARA T6

The SCARA model uses two rotations about the vertical axis and one vertical shaft displacement. The closed-form FK incorporates the simulated model's link offsets. The vertical component is independent of both rotation angles:

```text
z = 0.182 + q4       (metres)
```

The angular geometry is defined in [scara_fk.py](../scripts/scara_fk.py). Tool yaw is held at zero because the model predicts only position, not orientation.

### Niryo Ned

The Ned position mapping combines the elbow and shoulder rotations in a vertical plane, then rotates the resulting radial distance around the base. The model's zero-yaw direction is +y.

```text
wx = A + U*cos(q3) - V*sin(q3)
wy = B + U*sin(q3) + V*cos(q3)
radial = wy*cos(q2) + wx*sin(q2)
z = H - wy*sin(q2) + wx*cos(q2)
x = -radial*sin(q1)
y = radial*cos(q1)
```

The link offsets and shoulder height are defined in [ned_fk.py](../scripts/ned_fk.py). The wrist remains fixed.

### Simulator cross-check

The archived forward-kinematics measurements compare analytical TCP positions with simulator measurements at 20 poses per robot (four selected poses and 16 seeded random poses).

| Robot | Mean error (mm) | Maximum error (mm) | Settled poses |
| --- | ---: | ---: | ---: |
| SCARA | 0.119 | 0.120 | 20/20 |
| Ned | 0.425 | 3.320 | 20/20 |

SCARA shows an approximately constant z-offset. Ned's errors vary by pose. These values establish the agreement of analytical geometry with the simulator rather than ground truth on hardware.

Source: [SCARA FK precision](../results/fk_check_scara_fk_precision.csv) and [Ned FK precision](../results/fk_check_ned_fk_precision.csv).

## 3. Dataset construction

The generator samples strictly positive elbow values and otherwise uniform joint values over the configured ranges. It records the normalised joint vector and corresponding analytical TCP, removing duplicate positions by exact coordinate tuple. A fixed seed of 42 per robot determines the pool and shuffled partition order.

The normalisation and inverse transformations are:

```text
q_norm = 2 * (q - q_min) / (q_max - q_min) - 1
q = q_min + (q_norm + 1) / 2 * (q_max - q_min)
```

Each dataset row contains six fields:

| Column | Meaning |
| --- | --- |
| q1n, q2n, q3n | Normalised joints in [-1, 1] |
| x, y, z | TCP position in metres in the arm base frame |

The data consists of six nested training/validation subsets per arm, a separate 1,000-target test set, and its first 100 targets for the simulation experiment. The train and validation prefixes allow controlled comparisons of training scale. All supplied test coordinates are disjoint from the corresponding training and validation pools.

Training reads both arms' datasets and stacks them into a single input/target matrix using the respective one-hot flags.

## 4. Neural network and model selection

![Shared network](../results/figures/network.svg)

The final network shape is 5 -> 256 -> 256 -> 128 -> 3. ReLU is applied to hidden-layer affine transformations. The last affine layer predicts normalised joints directly. Inference clips to [-1, 1] before physical de-normalisation.

Training is implemented in NumPy: a cached forward pass, analytical backpropagation, He-normal initialisation, mini-batch Adam with first and second moment bias correction, and cosine learning-rate decay. The validation MSE is measured each epoch, and the weights with the best validation MSE are retained. Checkpoints are stored as arrays `W_i` and `b_i` and a `num_layers` value in the NPZ container.

| Dataset scale | Batch size | Epochs | Base learning rate |
| --- | ---: | ---: | ---: |
| Small | 32 | 350 | 0.003 |
| Medium | 64 | 350 | 0.003 |
| Large | 128 | 300 | 0.003 |

### Hyperparameter search

The search varies one factor at a time from a 128-128-64 baseline, with the medium train/validation partition, and does not use held-out targets for model selection.

| Hidden layout | Best validation MSE | SCARA validation TCP error (mm) | Ned validation TCP error (mm) |
| --- | ---: | ---: | ---: |
| 128-128-64 (baseline) | 0.000282 | 1.48 | 2.84 |
| 32-32 | 0.004791 | 5.13 | 13.04 |
| 64-64 | 0.000965 | 1.58 | 8.15 |
| 256-256-128 | 0.000232 | 1.23 | 2.29 |

The wider layout achieved the lowest validation loss and both validation TCP errors in the recorded search. The 0.001 and 0.01 learning-rate alternatives and 32/128 batch-size alternatives are documented in the [complete search CSV](../results/hyperparameter_search_medium.csv). This is a one-factor search, not an exhaustive optimisation.

The small, medium and large checkpoints each retain the same architecture. Differences in error reflect the training data scale and associated training settings, not different model widths.

## 5. Evaluation methodology

### Numerical evaluation

For each target from the held-out test set, the model generates physical joint predictions. Applying the robot's analytical FK to those predictions yields the predicted Cartesian TCP.

```text
TCP error = || target_xyz - FK(predicted_joints) ||_2
revolute joint error = atan2(sin(q_true - q_pred), cos(q_true - q_pred))
prismatic joint error = (q_true - q_pred)^2
```

The output contains position-error means and population standard deviations in metres. The revolute error is a signed wrapped angular error in radians; the prismatic metric is squared displacement (m²). Absolute joint errors are also retained in their physical units. The position summary includes statistics for the first 100 targets so that analytical predictions and physics evaluation can be compared over the same subset.

### Webots evaluation

The [WebotsArm adapter](../controllers/webots_arm.py) reads the TCP relative to DEF ARM, commands robot-specific motors (clamped to the motor limits) and keeps fixed joints at zero. Joint sensors and TCP displacement checks are used to wait for settlement; the measured TCP is returned on a stall or timeout as well. Both arms use the same test-set evaluation workflow, which writes one row per target and a summary per model.

The demo workflow reads the red target node relative to the robot frame, applies shared network inference and sends motor commands continuously.

### Position error results

Mean ± population standard deviation in millimetres:

| Model | Robot | Analytical (1,000) | Analytical subset (100) | Webots (100) |
| --- | --- | ---: | ---: | ---: |
| Small | SCARA | 1.93 ± 1.42 | 1.88 ± 1.42 | 4.08 ± 6.11 |
| Small | Ned | 3.86 ± 3.25 | 3.43 ± 2.34 | 3.47 ± 2.35 |
| Medium | SCARA | 1.24 ± 0.99 | 1.30 ± 1.14 | 3.56 ± 6.20 |
| Medium | Ned | 2.44 ± 1.96 | 2.21 ± 1.40 | 2.26 ± 1.43 |
| Large | SCARA | 0.84 ± 0.72 | 0.76 ± 0.55 | 3.15 ± 6.27 |
| Large | Ned | 1.87 ± 1.23 | 1.71 ± 0.86 | 1.74 ± 0.95 |

For consistency, compare the 100-target analytical subset to the 100-target Webots results. The original recorded results and their population standard deviations are included in the [analytical CSV](../results/analytical_ik_position_errors.csv), [joint-error CSV](../results/analytical_ik_joint_errors.csv) and [Webots summary CSV](../results/webots_ik_position_errors.csv).

### Reachability and simulator contact

![SCARA vertical target versus measured vertical position](../results/figures/scara_webots_z.svg)

The simulated SCARA shaft encounters floor contact at approximately 9.3 mm from the reference plane. The large checkpoint's full SCARA Webots mean is 3.15 mm, including 17 targets beneath the effective clearance. Recalculating the mean for the 83 targets at or above that threshold gives approximately 0.76 mm. This is a post-hoc diagnostic rather than a replacement for the all-target result. A position-only kinematic model does not account for contact.

Ned's analytical and simulator errors remain close on the matched 100-target subset. Its coupled three-dimensional geometry is harder for the tested model to approximate than the SCARA's decoupled vertical mechanism. Near-axis targets can introduce substantial variation in the predicted base angle even when Cartesian position error is small.

Future work could enforce workspace feasibility during sampling and add collision-aware trajectory planning, orientation control and comparisons with traditional numerical IK.

## 6. Module interfaces

| Module/interface | Responsibility |
| --- | --- |
| `robot_config.FK_FUNCTIONS` | Dispatch robot-specific FK implementation. |
| `normalise_joints(joints, robot)` | Transform physical units into the shared output space. |
| `denormalise_joints(q_norm, robot)` | Restore robot-specific physical joint units. |
| `make_datasets.make_arm_datasets(robot)` | Create reproducible nested datasets. |
| `train_nn.train_network(...)` | Train an MLP and return the best-validation checkpoint and history. |
| `mlp.load_model(path)` | Load a portable NPZ model. |
| `mlp.predict_joints(model, robot, xyz)` | Predict de-normalised joints for a Cartesian target. |
| `evaluate_fk.evaluate_model_on_arm(model, robot, samples)` | Compute analytical TCP and joint-error statistics. |
| `WebotsArm.move_and_measure(active_joints, ...)` | Command motor values, wait for motion to settle, and measure the TCP. |
| `evaluate_webots.combine_summaries()` | Combine recorded per-arm model results. |

The shared configuration and inference boundaries keep the numerical modules independent of the simulator. Training, evaluation and runtime control all use the same robot flag and normalisation definitions, reducing the risk of incompatible inputs or units.

## 7. Reproducibility

The included dataset files came from the original archived project containing byte-identical checkpoints to the supplied source. Numerical evaluation was rerun in an isolated copy with the archived datasets and checked against all six position and eighteen joint summary rows. The largest observed difference in these numerical records was below 3e-17 in their respective stored units. Simulator sample summaries were independently aggregated and checked within numerical tolerance; the simulation itself was not rerun during portfolio preparation.

Eight added offline regression tests run with the Python standard library's unittest framework and NumPy. They cover configuration, dataset structure, inference and result reproducibility. The original training histories, model weights and numerical result CSV contents are retained.

The simulator assets are version-pinned to Webots R2023b. Retraining or regenerating synthetic coordinates may not produce byte-identical files on all Python and BLAS implementations.

## Further reading

- Cyberbotics, [Webots robot simulator](https://cyberbotics.com/).
- Kingma and Ba, *Adam: A Method for Stochastic Optimization*, ICLR 2015.
- He et al., *Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification*, ICCV 2015.
- Loshchilov and Hutter, *SGDR: Stochastic Gradient Descent with Warm Restarts*, ICLR 2017.
- Harris et al., *Array programming with NumPy*, Nature 585, 357-362 (2020).
