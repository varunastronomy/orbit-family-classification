# Orbit Family Classification with Calibrated Abstention

![Synthetic orbit families plotted by estimated eccentricity and inclination](assets/cover.webp)

Classify synthetic orbit-family windows using position, velocity, and covariance from the Project 2 gated EKF. Compare a logistic-regression summary model with a compact PyTorch temporal CNN, then measure what happens when each receives physics-derived features. The selected model can withhold a label when its confidence or empirical class support falls below the validation policy.

## Held-out results

The reference benchmark uses **706 independently seeded trajectories and 8,472 windows**. The known and unfamiliar tests contain 144 and 160 trajectories, respectively. Each trajectory contributes four 20-sample windows at one-minute cadence in each of three conditions. Base trajectories are assigned to splits before simulation variants and windows are generated. A complete run took **73 seconds** on an Intel Core i7-7500U with four dataset workers and two PyTorch CPU threads.

| Model | Inputs | Known-class macro-F1 |
| --- | --- | ---: |
| Logistic regression on window summaries | Estimated Cartesian state and quality signals | 61.73% |
| Logistic regression on window summaries | Adds orbital features | 100.00% |
| Temporal CNN | Estimated Cartesian state and quality signals | 64.81% |
| Temporal CNN | Adds orbital features | 99.94% |

The CNN with physics features won model selection on the separate selection split by negative log-likelihood after tying the summary model on macro-F1. In the final known-family test, the simpler physics-feature model classified all 1,728 windows correctly. The selected CNN missed one. Physics features accounted for the large gain in this simulator.

### What abstention changes

| Held-out windows | Confidence only accepted | Confidence and orbital-support gates accepted |
| --- | ---: | ---: |
| Known families | 99.1% | 98.4% |
| Middle inclination | 33.8% | 0.0% |
| Near polar | 100.0% | 0.0% |
| Intermediate eccentricity | 35.2% | 0.0% |
| Larger orbits with overlapping eccentricity and inclination | 97.1% | 97.1% |
| All unfamiliar families | 66.5% | 24.3% |

- The combined policy kept **1,701 of 1,728** known windows. All 1,701 accepted labels were correct in this test. Before applying the gates, **87.2%** of unfamiliar windows received at least 90% confidence for a known label.
- The out-of-support check rejected all 1,440 unfamiliar windows from the three families that differ along the support axes. It accepted **466 of 480** windows in the larger-orbit family because eccentricity and inclination overlap the known ranges. Applying only these two support axes leaves changes in orbital size undetected.
- On the corrupted known windows, temperature scaling reduced negative log-likelihood from **0.00220 to 0.00139** and ten-bin expected calibration error from **0.190% to 0.125%**. High classification accuracy concentrated confidence in the upper bin. These estimates concern synthetic known-class windows.

See the [full report](results/report.json) for known-family confusion matrices, temperature scaling, the selective accuracy–coverage sweep, and confidence bins by condition. The [window decisions](results/decisions.csv) retain trajectory IDs so repeated windows can be evaluated at the trajectory level.

## Animated demos

| Physics feature ablation | Confidence and support gates |
| --- | --- |
| ![Animated comparison of four orbit classification models on known-family macro-F1](assets/physics-ablation.gif) | ![Animated comparison of accepted known and unfamiliar windows for two abstention policies](assets/abstention-replay.gif) |

## Reproduce

~~~bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.12.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pytest -q
OPENBLAS_NUM_THREADS=1 python data.py --out runs/dataset
OPENBLAS_NUM_THREADS=1 python benchmark.py runs/dataset --out runs/reference
python visuals.py runs/reference/report.json runs/dataset --out runs/visuals
~~~

Use `--seed` to regenerate independent trajectory sets. The [split manifest](results/manifest.csv) records the dataset seed keys and group IDs. The published model bundle contains numeric weights and metadata in a NumPy archive with pickle disabled.

### Run a saved model on a Project 2 sequence

~~~bash
python predict.py results/example_sequence.npz
~~~

The sample is a held-out near-polar orbit with gaps, high noise, and injected outliers. See the [saved inference output](results/example_decisions.json). The CLI reads `time_s`, `gated_state`, `gated_covariance`, and `gated_status` from the Project 2 NPZ format. Inputs require 60-second cadence and valid post-initialization samples. The JSON output records the time span, candidate, conditional known-class confidence, and reasons if a label was withheld. The same `predict()` interface and versioned model bundle are available for Project 4.

## Experimental protocol

- In the three known families, the semi-major axis is sampled from 12,200–25,200 km. Low-inclination and high-inclination families have similar eccentricity ranges with separated inclination bands. The eccentric family overlaps both inclination bands. The held-out larger-orbit family spans 28,500–36,000 km and overlaps the high-inclination family in eccentricity and inclination. All trajectories are fictional two-body simulations.
- Conditions are nominal position noise, observation gaps, and gaps with elevated noise and injected outliers. State estimation uses the Project 2 gated EKF and its validation-selected process-noise setting. The estimator source in [orbit.py](orbit.py) matches the pinned upstream implementation. [Project 2 source](https://github.com/varunastronomy/sparse-orbit-estimation-benchmark/blob/d758f91db085b7ddfe70c27ad31a643450d71703/orbit.py)
- The raw channels are estimated Cartesian position and velocity, log aggregate position uncertainty, and gap and rejection flags. The physics channels add eccentricity, inclination, and specific orbital energy computed from the estimates. Labels, simulation truth, and scenario names are excluded from features.
- Model weights and feature scaling use training data. Model selection, temperature fitting, and policy thresholds each use independent trajectory groups. Temperature scaling minimizes NLL with a penalty on log-temperature to stabilize the fit on nearly separable calibration data. Class support uses training medians and 5th–95th percentile ranges of window eccentricity and inclination. Thresholds use only known validation windows. Unfamiliar families appear only in the final test. [Temperature scaling reference](https://proceedings.mlr.press/v70/guo17a.html)
- These scores describe the specified simulator and synthetic label definitions, which use two of the same variables included in the physics features. Windows within a trajectory are correlated. The unfamiliar-family test includes a deliberate overlap in class-support coordinates and demonstrates incomplete rejection under distribution shift.
