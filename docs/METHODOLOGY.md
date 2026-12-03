# Methodology

A concise description of the methods, consistent with [SPECIFICATION.md](SPECIFICATION.md). It contains no results.

## Simulation

A normalized 2D descent environment (`AeroRLMPC/Descent-v0`) with a synthetic exponential atmosphere with anomaly layers, power-law shear, Ornstein-Uhlenbeck turbulence, 1-cosine gusts, sensor noise and vehicle-parameter randomization. Values are provisional and not physical data. The project is educational and non-operational.

## Controllers

- C1: cascaded PD/PID with gravity feedforward.
- C2: MPC-inspired controller, one linearized quadratic program per step on the nominal model with soft tilt and altitude limits and a fallback chain.
- C3: PPO (Stable-Baselines3, 2x64 tanh, normalized observations), deterministic actions at evaluation.
- C4: C2 plus a bounded residual PPO, u = clip(u_base + beta * a), with a zero-initialized output layer.

## Splits and paired evaluation

Training, validation, ID-test, three held-out splits and calm-nominal use disjoint seed ranges. For one evaluation seed every controller sees the same initial state, parameters, wind and sensor noise. Learned controllers are evaluated per training seed with the final checkpoint.

## Experiments

The pilot (3 seeds, reduced budget, validation seeds only) fixes the settings listed in [FROZEN_CONFIG.md](FROZEN_CONFIG.md). The main experiment evaluates all controllers on the four 200-episode test splits and calm-nominal (50 episodes). The specification text counts six test splits; `splits.yaml` defines four with 200 seeds, and validation is reserved for learning curves. Ablations (rho_beta, residual observation, initialization, MPC horizon, actuator lag) and sensitivity sweeps (T_max, k_D, rho_s on ID-test; landing thresholds re-scored from saved touchdown states) are exploratory. Budgets, seeds and steps actually completed are always reported.

## Statistics

Units: level L1 is the independent training seed, level L2 the matched evaluation episode. C1 versus C2 uses paired episodes. Learned versus non-learned uses per-seed differences; learned versus learned uses independent seed groups. Binary outcomes use exact McNemar. Continuous outcomes follow the pre-specified estimand: for the mean, a paired bootstrap interval and sign-flip permutation test, with paired t-test, Wilcoxon (Pratt) and trimmed-mean sensitivity analyses; Hodges-Lehmann or sign-test estimands where specified. Zero and tied differences are reported. Touchdown-conditional metrics are secondary and report excluded pairs. Hypotheses H1 to H4 are tested two-sided; H5 is a one-sided non-inferiority test (alpha 0.025) that is run only with a justified margin and is otherwise descriptive. Holm-Bonferroni is applied across the confirmatory rows. Training efficiency uses steps to a validation success threshold and the normalized trapezoidal area under the learning curve. Every reported number states the number of training seeds and evaluation episodes separately.

## Reproducibility

Each run records its configuration hash, git commit, package versions, hardware, seeds and timestamps (UTC and America/New_York). Training is resumable from checkpoints. `scripts/run_experiment.py` and `scripts/analyze_experiment.py` regenerate every table from the raw episode files.
