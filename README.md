# Dual-Arm Neural Inverse Kinematics

**A robot-conditioned neural network that predicts inverse kinematics for two distinct robot arms using analytical kinematics, synthetic training data, and Webots simulation.**

Python · NumPy · Robotics · Neural Networks · Forward & Inverse Kinematics · Webots R2023b

| Niryo Ned | Epson SCARA T6 |
| --- | --- |
| ![Niryo Ned following a target in Webots](docs/screenshots/ned-target.jpg) | ![Epson SCARA T6 reaching a target in Webots](docs/screenshots/scara-target.jpg) |

[Technical design](docs/TECHNICAL_DESIGN.md) | [Evaluation results](results/) | [Recorded simulation screenshots](docs/SCREENSHOTS.md)

## Problem and approach

Inverse kinematics maps a desired tool centre point (TCP) position to the joint configuration needed to reach it. A different analytical mapping is normally required for each robot geometry. This project investigates whether **one shared multilayer perceptron (MLP)** can learn the position-only inverse mapping for two substantially different manipulators.

The two robots are a Niryo Ned articulated arm with three active revolute joints and an Epson SCARA T6 with two active revolute joints and one prismatic joint. The network receives a robot identifier alongside the target Cartesian coordinates, predicts three normalised joint values, and converts those values to robot-specific physical motor commands.

The implementation combines geometric modelling, repeatable dataset generation, neural network training from scratch using NumPy, offline kinematic evaluation and physics-based simulator validation. Three independently trained checkpoints use the same architecture and progressively larger datasets.

## Results at a glance

<details>
<summary>Evaluation scope</summary>

Analytical inverse-kinematics evaluation uses 1,000 held-out TCP targets per arm. Webots evaluation uses the first 100 of those targets per arm, with each of the three models tested on both robots. Simulation results include targets affected by floor contact.

</details>

| Training scale | Analytic FK: SCARA | Analytic FK: Ned | Webots: SCARA | Webots: Ned |
| --- | ---: | ---: | ---: | ---: |
| Small | 1.93 mm | 3.86 mm | 4.08 mm | 3.47 mm |
| Medium | 1.24 mm | 2.44 mm | 3.56 mm | 2.26 mm |
| Large | **0.84 mm** | **1.87 mm** | **3.15 mm** | **1.74 mm** |

Values are mean Euclidean TCP position error, from the archived [analytical results](results/analytical_ik_position_errors.csv) and [Webots results](results/webots_ik_position_errors.csv). Lower is better. These are simulation and analytical measurements, not accuracy measurements on physical robots.

![Mean position errors by robot and training scale, with standard deviation](results/figures/position_errors.svg)

### Engineering findings

- **Data scaling:** Increasing the combined training set from 1,600 to 32,000 samples reduced analytical mean error from 1.93 to 0.84 mm for SCARA and from 3.86 to 1.87 mm for Ned.
- **Cross-robot conditioning:** A one-hot robot identifier allows the same network weights to represent two robot geometries and different physical joint units.
- **Independent validation:** The geometric FK functions were checked against measured Webots TCP positions at 20 poses per robot. Mean differences were 0.12 mm for SCARA and 0.43 mm for Ned.
- **Simulation limitation:** For the large model, 17 of 100 SCARA evaluation targets fell below the effective simulated floor clearance (approximately 9.3 mm). The full simulator mean of 3.15 mm includes these targets; the exploratory mean for the other 83 targets is approximately 0.76 mm. The evaluation exposed a physical feasibility problem that analytical FK alone does not detect.

## System architecture

![End-to-end pipeline: analytical FK, synthetic datasets, robot-conditioned neural network, joint conversion and evaluation](results/figures/pipeline.svg)

```mermaid
flowchart TD
    CONFIG["Shared robot configuration<br/>Joint ranges, flags, FK functions"]
    SAMPLE["Seeded joint-space sampling"]
    FK["Analytical forward kinematics"]
    DATA["Nested training and validation datasets<br/>Independent test targets"]
    TRAIN["NumPy MLP training"]
    MODEL["Portable NPZ checkpoint"]
    TARGET["Robot flag + target TCP"]
    INFER["Shared inference interface"]
    MOTOR["Robot-specific de-normalisation and clamping"]
    SIM["Webots controller and measured TCP"]
    OFFLINE["Analytical FK evaluator"]
    RESULTS["CSV metrics and figures"]

    CONFIG --> SAMPLE
    CONFIG --> FK
    SAMPLE --> FK --> DATA --> TRAIN --> MODEL
    CONFIG --> INFER
    MODEL --> INFER
    TARGET --> INFER --> MOTOR
    MOTOR --> SIM
    INFER --> OFFLINE
    FK --> OFFLINE
    SIM --> RESULTS
    OFFLINE --> RESULTS
```

### Neural architecture

![Robot-conditioned MLP architecture](results/figures/network.svg)

The model has a five-dimensional input, three ReLU hidden layers of widths 256, 256 and 128, and a linear three-dimensional output. Joint predictions are clipped to [-1, 1] at inference time and de-normalised with the appropriate robot's joint ranges.

| Parameter | Choice |
| --- | --- |
| Input | `[is_scara, is_ned, x, y, z]` |
| Output | Three normalised joint values |
| Hidden layers | 256 / 256 / 128, ReLU |
| Loss | Mean squared error on normalised joints |
| Optimiser | Mini-batch Adam with bias correction |
| Learning rate | 0.003 with cosine decay |
| Initialisation | He-normal weights, seed 42 |
| Checkpoint criterion | Lowest validation loss |
| Training framework | NumPy only; no external deep-learning framework |

The architecture was selected through a controlled one-factor-at-a-time hyperparameter search using the medium training/validation dataset. The held-out test sets are not used for training or model selection.

## Software engineering principles

| Principle | Implementation |
| --- | --- |
| **High cohesion** | Distinct modules own robot geometry, dataset generation, model training, inference, evaluation and simulator interaction. |
| **Loose coupling** | The numerical kinematics and network modules do not depend on the Webots runtime. The same inference interface supports offline evaluation and both simulator controllers. |
| **Single source of truth** | Shared robot configuration defines flags, active joints, joint limits, normalisation, de-normalisation and FK function selection. |
| **Separation of concerns** | Training and model serialisation are distinct from runtime inference; figure generation consumes saved results rather than simulator state. |
| **Reusability** | One Webots arm adapter implements motor commands, sensor settling, TCP measurement, evaluation and target tracking for both robots. |
| **Reproducibility** | Seeded dataset construction, fixed train/validation/test splits, portable checkpoints and CSV result archives support independent verification. |
| **Testability** | Forward kinematics, model inference, dataset invariants and recorded evaluation metrics can be checked without Webots. |

## Robot configuration

| Property | Niryo Ned | Epson SCARA T6 |
| --- | --- | --- |
| Active joints | `joint_1`, `joint_2`, `joint_3` | `base_arm_motor`, `arm_motor`, `shaft_linear_motor` |
| Joint units | rad, rad, rad | rad, rad, m |
| Input robot flag | (0, 1) | (1, 0) |
| Sampling ranges | [-2.8, 2.8], [-0.8, 0.8], [0, 1.3] | [-0.73, 0.73], [0, 0.83], [-0.2, 0] |
| Fixed joints | Wrist joints 4, 5 and 6 | Shaft rotation |
| FK implementation | [ned_fk.py](scripts/ned_fk.py) | [scara_fk.py](scripts/scara_fk.py) |

Sampling stays on a constrained positive-elbow branch to reduce inverse-kinematics ambiguity. It does not establish global uniqueness or guarantee feasibility in the simulated scene.

## Dataset design

Uniform physical joint samples are mapped through analytical FK to Cartesian TCP targets; joints are normalised for regression. A 20,000-sample pool per robot is randomly shuffled and split into training and validation partitions. Smaller datasets are nested prefixes of the same partitions.

| Dataset | Per-arm training | Per-arm validation | Combined training | Combined validation |
| --- | ---: | ---: | ---: | ---: |
| Small | 800 | 200 | 1,600 | 400 |
| Medium | 4,000 | 1,000 | 8,000 | 2,000 |
| Large | 16,000 | 4,000 | 32,000 | 8,000 |

An independent 1,000-sample test set per robot excludes previously generated TCP positions. The first 100 samples form the Webots evaluation subset. All original dataset files and three saved checkpoint files are supplied so the numerical results can be checked without retraining.

![Training and validation MSE across epochs for each dataset size](results/figures/training_curves.svg)

## Getting started

### Requirements

- Python 3.11 recommended (the numerical checks were run with Python 3.11).
- NumPy, installed using [requirements.txt](requirements.txt).
- Webots R2023b for physics simulation and interactive target tracking.
- A network connection may be needed on first use to resolve the version-pinned external Webots PROTO assets.

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, activate the environment with `.\.venv\Scripts\Activate.ps1` in PowerShell.

In Webots preferences, configure the Python interpreter to the environment containing NumPy.

### 1. Run the supplied models

Open either [ned_demo.wbt](worlds/ned_demo.wbt) or [scara_demo.wbt](worlds/scara_demo.wbt) in Webots and start the simulation. Select the red target sphere (DEF TARGET) and move it within the sampled workspace. The controller predicts joints and follows the target. Its console reports target coordinates, commanded joints, analytical position error and measured TCP error.

The arm's `controllerArgs` selects the checkpoint: `small`, `medium` or `large` (default).

### 2. Reproduce the offline evaluation

```bash
python scripts/scara_fk.py
python scripts/ned_fk.py
python scripts/evaluate_fk.py
python scripts/evaluate_webots.py --combine-only
python scripts/make_figures.py
```

The analytical evaluation uses the included models and test datasets and recreates the position and joint-error CSVs. The combine-only command reconstructs the consolidated Webots table from the recorded per-arm summaries without launching the simulator.

### 3. Reproduce the simulation experiments

Run forward-kinematics checks by opening `worlds/scara_fk_check.wbt` and `worlds/ned_fk_check.wbt`. Each controller compares 20 analytical poses to the measured TCP. Set three joint values in `controllerArgs` to check a single pose instead.

Next, run the offline evaluation to create the reduced test subsets, then:

```bash
python scripts/evaluate_webots.py
```

The script finds Webots on PATH, via `WEBOTS_HOME`, or in common installation directories and executes both evaluation worlds sequentially. Alternatively, launch each evaluation world manually and use the combine-only command.

### 4. Regenerate data or train new checkpoints (optional)

```bash
python scripts/make_datasets.py
python scripts/tune_hyperparameters.py --size medium
python scripts/train_nn.py
```

Hyperparameter tuning records validation-only comparisons without replacing the checkpoints. The training script writes new checkpoints and histories. Regenerating data or retraining replaces the corresponding local outputs; retain backups if comparing with the archived results. The random seeds are fixed, but floating-point rounding and differences between NumPy/BLAS versions can produce small numeric differences on another system.

## Repository structure

```text
dual-arm-neural-ik/
├── scripts/
│   ├── robot_config.py         # Shared robot model and joint ranges
│   ├── scara_fk.py             # SCARA analytical forward kinematics
│   ├── ned_fk.py               # Ned analytical forward kinematics
│   ├── make_datasets.py        # Seeded synthetic datasets
│   ├── train_nn.py             # MLP training, Adam and checkpoint selection
│   ├── tune_hyperparameters.py # Validation-only hyperparameter search
│   ├── mlp.py                  # Portable checkpoint loading and inference
│   ├── evaluate_fk.py          # Analytical held-out evaluation
│   ├── evaluate_webots.py      # Simulation batch execution and aggregation
│   └── make_figures.py         # Result visualisation
├── controllers/               # Shared arm adapter and Webots controllers
├── worlds/                    # Pose-check, evaluation and demo worlds
├── protos/                    # Adapted Ned robot model and meshes
├── datasets/                  # Original nested datasets and test targets
├── models/                    # Three saved NPZ checkpoints
├── results/                   # CSV experiment records and figures
├── docs/                      # Technical design and simulation screenshots
├── tests/                     # Offline regression checks
└── requirements.txt
```

## Verification

```bash
python -m unittest discover -s tests -v
```

Eight offline regression tests cover robot flags, joint normalisation, SCARA shaft motion, model shapes, prediction ranges, dataset nesting and separation, analytical metrics, and consistency between recorded simulator samples and summary metrics. All eight passed during portfolio preparation. The analytical evaluation was also rerun using the supplied checkpoints and datasets, reproducing all six archived position-error rows and eighteen joint-error rows within floating-point tolerance.

The archived Webots runs are retained as experiment evidence. Their aggregation has been verified, but the simulator was not rerun during this repository preparation.

## Limitations and extensions

- Position-only IK; wrist orientation and full six-axis inverse kinematics are outside the current scope.
- The learned mapping is restricted to the sampled joint ranges and a selected elbow branch.
- Simulation contact, joint limits and workspace boundaries must also be respected; analytical reachability is not a guarantee of collision-free motion.
- Near-axis TCP targets make Ned's base-yaw prediction sensitive; alternative IK solutions and singularities require further handling.
- A future study could add workspace feasibility masks, collision-aware training, output uncertainty, physical calibration, or controlled comparison against numerical IK solvers.

## Asset provenance

The adapted Ned PROTO and meshes retain the original Cyberbotics copyright and Webots asset-use notice. The world layouts and TCP supervisor helper are adapted from supplied simulation resources; the helper was modified to print once per second. The SCARA world references the Webots R2023b SCARA T6 asset. See [asset provenance](docs/ASSET_PROVENANCE.md) for details and verify the asset terms before redistribution.

## Contributors

This is a collaborative five-developer project:

- **Gopikrishnan Gopysh**
- **Ross Bannerman**
- **Aryan Satghare**
- **Tehan Miskin**
- **Taha Faisal**

The experimental design, code and results were reviewed by the team. Generative AI assisted with implementation, debugging and refactoring, as documented in the team's original development records.
