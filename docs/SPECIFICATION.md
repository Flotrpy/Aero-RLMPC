# Aero-RLMPC — Technical Specification

**Hybrid Model Predictive Control with Residual Reinforcement Learning for Disturbance-Robust Descent in a Synthetic 2D Atmosphere**

| Field | Value |
|---|---|
| Author | Affan Shaik |
| Repository | https://github.com/Flotrpy/Aero-RLMPC |
| Status | Draft v0.1, awaiting author approval |
| Date | 2026-12-02 (EST) |
| Budget | $0 (CPU-only; free, open-source tools only) |

> **Scope statement.** Aero-RLMPC is an **educational, non-operational** research testbed. It uses **normalized, dimensionless toy physics**. No parameter, controller gain or trained policy corresponds to, or should be transferred to, any real vehicle. The project studies *control methodology* (MPC, PPO, residual RL), not the design of real flight systems.

---

## 1. Project Overview and Motivation

### 1.1 Problem
A simplified rigid body descends through a synthetic, stratified atmosphere and must reach a soft touchdown inside a target zone. Along the way it faces altitude-dependent density, wind shear, stochastic turbulence, discrete gusts and parameter uncertainty.

### 1.2 Why a hybrid controller
- **MPC** handles constraints explicitly and is interpretable. Its performance, however, degrades when its internal model is wrong (unmodeled wind, wrong density, wrong mass or drag).
- **Model-free RL (PPO)** can adapt to unmodeled effects. It needs a lot of samples, gives no explicit constraint handling, and may generalize poorly outside its training distribution.
- **Residual RL** learns a bounded correction on top of a structured controller. It is meant to keep the strengths of the structured controller while learning to compensate for the mismatch between the model and reality.

### 1.3 Project concept (preserved)
A 2D educational atmospheric descent simulation in which a **hybrid MPC + residual-PPO** controller is compared against **standalone MPC**, **standalone PPO** and a **classical baseline (PID)** under controlled, reproducible disturbance conditions.

---

## 2. Research Objectives, Questions and Hypotheses

### 2.1 Objectives
- **O1.** Build a reproducible, open 2D descent simulator with synthetic atmospheric density, wind and uncertainty models.
- **O2.** Implement four controllers behind a common interface: PID baseline, standalone MPC, standalone PPO, and the hybrid MPC + residual PPO.
- **O3.** Measure performance, robustness, constraint adherence, sample efficiency and computational cost under in-distribution (ID) and out-of-distribution (OOD) conditions.
- **O4.** Report results with statistically sound methods: multiple seeds, confidence intervals, paired tests and multiple-comparison correction.

### 2.2 Research questions
- **RQ1.** Does a residual PPO correction improve MPC's touchdown performance when MPC's internal model is wrong?
- **RQ2.** Does the hybrid generalize to unseen disturbance regimes better than standalone PPO?
- **RQ3.** Does the hybrid reach a given performance level with fewer environment interactions than standalone PPO?
- **RQ4.** Does a bounded residual preserve MPC's constraint-adherence behavior?
- **RQ5.** What is the computational cost of each controller per control step?

### 2.3 Pre-registered hypotheses
These are fixed before any experiment is run. Negative or null results will be reported as they are.

| ID | Hypothesis | Primary metric |
|---|---|---|
| H1 | Hybrid success rate > MPC success rate (ID and OOD-wind) | Success rate |
| H2 | Hybrid's ID→OOD performance drop < PPO's ID→OOD drop | Δ success rate, Δ touchdown error |
| H3 | Hybrid reaches the success threshold (e.g., 80%) in fewer env steps than PPO | Steps-to-threshold |
| H4 | Hybrid's constraint-violation rate ≤ MPC's rate + a small margin (non-inferiority, margin 2 percentage points) | Violation rate |

### 2.4 Established methods vs. proposed contributions

| Established (cited, not claimed) | Proposed contribution of this project |
|---|---|
| MPC / receding-horizon control (Rawlings, Mayne & Diehl; Camacho & Bordons) | An open, CPU-only, reproducible **benchmark testbed** for hybrid MPC–RL descent control in a synthetic atmosphere |
| PPO (Schulman et al., 2017) | A **controlled four-way comparison** (PID / MPC / PPO / Hybrid) under identical disturbance realizations (common random numbers) |
| Residual policy learning (Silver et al., 2018; Johannink et al., 2019) | An **ID-vs-OOD generalization protocol** over wind, density and parameter shifts |
| Domain randomization (Tobin et al., 2017; Peng et al., 2018) | **Ablations** of residual authority β, MPC horizon, observation design and residual initialization |
| Dryden-style turbulence filtering (MIL-F-8785C / MIL-HDBK-1797), 1−cosine discrete gusts, power-law wind shear, exponential atmosphere | A **simplified, normalized** combination of these as an educational disturbance model (explicitly *not* a validated atmospheric model) |
| Statistical evaluation practice for RL (Henderson et al., 2018; Agarwal et al., 2021) | A **pre-registered** hypothesis and statistics plan applied to the comparison above |

The claims are deliberately modest. This project does **not** claim a new RL algorithm, a new MPC formulation, or real-world applicability.

---

## 3. System Architecture

```
                 ┌──────────────────────── Scenario / Config (YAML, seed) ───────────────────────┐
                 │                                                                                │
         ┌───────▼────────┐    ρ(z), w(z,t), params θ_true     ┌─────────────────────────────┐     │
         │  Atmosphere &  │ ─────────────────────────────────▶ │  Plant: 2D rigid-body        │     │
         │  Disturbances  │                                    │  dynamics (RK4, true params) │     │
         └────────────────┘                                    └──────────────┬──────────────┘     │
                                                                              │ s_k                 │
                                                               ┌──────────────▼──────────────┐     │
                                                               │ Sensor model (noise, o_k)    │     │
                                                               └──────────────┬──────────────┘     │
                                                                              │ o_k                 │
     ┌───────────────────────────────── Controller interface ────────────────┴──────────────────┐ │
     │  PID baseline │ MPC (nominal model, CVXPY+Clarabel) │ PPO (SB3) │ Hybrid: Π_U(u_MPC + β·a_RL) │ │
     └───────────────────────────────────────────────┬──────────────────────────────────────────┘ │
                                                     │ u_k                                         │
                                                     ▼                                             │
                                     Actuator model (saturation, optional lag) ──▶ Plant           │
                                                                                                   │
     Evaluation runner ── logs per-step & per-episode data ──▶ Metrics ──▶ Statistics ──▶ Figures / Dashboard
```

### 3.1 Design principles
1. **Single source of truth for physics.** The plant and the MPC's internal model share the same code. The MPC uses *nominal* parameters, while the plant uses *true (randomized)* ones.
2. **Common controller interface.** Every controller implements `reset(seed)` and `act(obs) -> u`, plus `info` (solve time, fallback flags).
3. **Determinism.** Every stochastic source draws from a seeded `numpy.random.Generator` derived from one episode seed (`SeedSequence.spawn`).
4. **Configuration-driven.** Experiments are defined by versioned YAML configs, never by hard-coded values.
5. **Separation of concerns.** Environment, controllers, training, evaluation, statistics and visualization are independent modules.

---

## 4. Simulation Environment (Normalized Toy Physics)

### 4.1 Units
All quantities are dimensionless. Nominal values are g = 1, m = 1, I = 1, initial altitude scale z₀ ≈ 1. Time is in normalized units with control period Δt = 0.05 and plant integration sub-step Δt/4.

### 4.2 State, inputs and observations
- State: **s** = [x, z, vₓ, v_z, θ, ω]ᵀ, where x is horizontal position (target at x = 0), z is altitude (ground at z = 0), θ is tilt from vertical and ω is angular rate.
- Inputs: **u** = [T, τ]ᵀ, with normalized thrust T ∈ [0, T_max] and torque τ ∈ [−τ_max, τ_max]. Nominal values are T_max = 2.0 (thrust-to-weight 2) and τ_max = 0.5.
- Observation: **o** = s + η, η ~ 𝒩(0, Σ_obs), plus time-to-go. Wind is **not** directly observed.

### 4.3 Episode
- Initial conditions are sampled from a box: x₀ ∈ [−0.5, 0.5], z₀ ∈ [0.9, 1.1], vₓ₀ ∈ [−0.1, 0.1], v_z₀ ∈ [−0.2, 0], θ₀ ∈ [−0.1, 0.1].
- **Success (soft touchdown):** z ≤ 0 with |x| ≤ 0.05, |v_z| ≤ 0.10, |vₓ| ≤ 0.10 and |θ| ≤ 0.15.
- **Failure:** hard touchdown, |θ| > θ_max = 0.8, |x| > 2 (out of bounds), or timeout (t > 15).

These thresholds are initial values. They will be tuned once, during the pilot phase only, and then frozen before the main experiments.

---

## 5. Mathematical Foundations

### 5.1 Plant dynamics
Relative airspeed: **v**_rel = **v** − **w**(z, t).

Normalized density (exponential atmosphere with synthetic anomaly layers):
ρ(z) = ρ_s · exp(−z / H) · (1 + Σⱼ aⱼ · exp(−(z − zⱼ)² / (2σⱼ²)))

Quadratic drag (lumped coefficient k_D): **a**_D = −k_D · ρ(z) · ‖**v**_rel‖ · **v**_rel

Equations of motion:
- ẍ = (T/m) sin θ + a_D,x
- z̈ = (T/m) cos θ − g + a_D,z
- θ̇ = ω
- ω̇ = τ / I − c_ω ω

Integration uses classical RK4 with zero-order-hold inputs over each control period. Nominal parameter vector: p_nom = (m, I, k_D, c_ω, ρ_s, H) = (1, 1, 0.5, 0.2, 1, 1).

### 5.2 Wind model (simplified, normalized)
**w**(z, t) = **w**_shear(z) + **w**_turb(t) + **w**_gust(t)

- **Shear (power law):** w_shear,x(z) = W̄ · (max(z, z_min) / z_ref)^α, with α ∈ [0.1, 0.3].
- **Turbulence (Dryden-inspired first-order filter, discretized Ornstein–Uhlenbeck):**
  w_turb[k+1] = e^(−Δt/τ_c) · w_turb[k] + σ_w · √(1 − e^(−2Δt/τ_c)) · ξ_k, with ξ_k ~ 𝒩(0, 1).
  The stationary variance is σ_w², which is checked by tests. The vertical component uses σ_w,z = 0.5 · σ_w,x.
- **Discrete gusts (1−cosine):** w_gust(t) = (A/2) · (1 − cos(π(t − t_g)/d_g)) for t ∈ [t_g, t_g + 2d_g]. Onset time, amplitude and duration are random.

Wind severity levels:

| Level | W̄ | σ_w | Gust amplitude A |
|---|---|---|---|
| calm | 0 | 0 | 0 |
| light | U[0, 0.1] | 0.02 | 0 |
| moderate | U[0, 0.2] | 0.05 | U[0, 0.15] |
| severe (OOD) | U[0.2, 0.35] | 0.10 | U[0.15, 0.3] |

### 5.3 Uncertainty model
- **Parametric (domain randomization):** each p ∈ {m, I, k_D, c_ω, ρ_s, H} is sampled as p = p_nom · (1 + δ), with δ ~ U[−r, r]. The training range is r = 0.2; the OOD range is r ∈ [0.2, 0.4] (outside the training range).
- **Sensing:** Gaussian observation noise with per-state standard deviation (default 1% of nominal state scale).
- **Actuation:** saturation always applies. An optional first-order lag u_applied ← u_applied + (Δt/τ_a)(u_cmd − u_applied) is off by default and used as an ablation.

### 5.4 Linearization for MPC
At each control step k, the nominal model (p_nom, **w** = 0, anomalies off) is linearized about the current estimate (ŝ_k, u_{k−1}). Jacobians are computed analytically and verified against finite differences in tests. The model is discretized with a matrix exponential (ZOH, `scipy.linalg.expm` on the augmented matrix):
s_{i+1} ≈ A_k s_i + B_k u_i + c_k (affine term).

### 5.5 MPC optimal-control problem (standalone and inside the hybrid)
minimize over u₀…u_{N−1}, s₀…s_N, ε:
 Σᵢ ( ‖sᵢ − s_ref,i‖²_Q + ‖uᵢ − u_ref‖²_R + ‖uᵢ − uᵢ₋₁‖²_{R_Δ} ) + ‖s_N − s_ref,N‖²_P + λ_ε ‖ε‖₁

subject to:
- s₀ = ŝ_k and s_{i+1} = A_k sᵢ + B_k uᵢ + c_k
- 0 ≤ Tᵢ ≤ T_max and |τᵢ| ≤ τ_max (hard constraints)
- |θᵢ| ≤ θ_lim + ε and zᵢ ≥ −ε (soft constraints, slack ε ≥ 0)

Further details:
- **Reference:** a glide-path profile with x_ref = 0 and descent rate v_z,ref(z) = −max(v_min, κ z) (slows near the ground), θ_ref = 0. The input reference u_ref is hover thrust.
- **Terminal cost P** comes from the discrete algebraic Riccati equation (`scipy.linalg.solve_discrete_are`) at hover.
- **Defaults:** N = 20 (1.0 normalized time units). The weights Q, R, R_Δ are tuned once during the pilot on calm conditions, then frozen.
- **Implementation:** a CVXPY problem using `cp.Parameter`s (DPP-compliant, compiled once), solved with Clarabel and warm-started from the shifted previous solution.
- **Fallback chain:** solver failure → shifted previous plan → PID. Every fallback is logged and counted as a metric.

### 5.6 Standalone PPO
- Policy a = π_θ(o_PPO) ∈ [−1, 1]², affinely mapped to the input box.
- Observation: normalized ŝ, time-to-go and the previous action.
- Implementation: Stable-Baselines3 PPO with an MLP of 2×64 tanh units, separate policy and value networks, `VecNormalize` for observations, and GAE (λ = 0.95, γ = 0.99). Hyperparameters start at SB3/rl-zoo defaults, receive limited tuning on the training distribution only, and are then frozen and reported.

### 5.7 Hybrid: MPC + residual PPO (proposed architecture)
u_k = Π_U( u_MPC,k + β ⊙ a_k ), where a_k = π_θ(o_res,k) ∈ [−1, 1]²

- **β** is the residual authority per input channel. The default is β = 0.2 · (u_max − u_min); this is ablated.
- **Π_U** projects onto the input box. Because the input set is a box, this is simple clipping. State-constraint safety still relies on MPC's soft constraints, so the hybrid has **no formal safety guarantee**, and this is stated as a limitation.
- **o_res** = [normalized ŝ, u_MPC,k, MPC predicted next state, time-to-go]. Giving the policy the MPC action and prediction lets it learn a correction tied to the model mismatch.
- **Near-zero initialization:** the final policy layer is scaled down so the hybrid starts at MPC-level behavior (Silver et al., 2018).
- **Training** uses PPO with identical reward, budget and seeds as standalone PPO, so the comparison is fair.

### 5.8 Reward (shared by PPO and hybrid)
r_k = −w_x |x| − w_v ‖**v** − **v**_ref(z)‖ − w_θ |θ| − w_u ‖u − u_hover‖² − w_c · 𝟙[constraint violated]

Terminal terms: +R_succ on success, −R_fail on failure, and a shaped touchdown-quality term. Reward weights are fixed in config, reported, and never used as evaluation metrics. Evaluation uses only the task metrics in §8.

### 5.9 Classical baseline: cascaded PID
- **Outer loop:** PD on (x, vₓ) → desired tilt θ_des (saturated). PID on (z, v_z) relative to the glide-path → thrust T, with gravity feedforward and anti-windup.
- **Inner loop:** PD on (θ − θ_des, ω) → τ.
- Gains are tuned once on calm, nominal conditions using a documented procedure (grid search over a fixed seed set), then frozen.

---

## 6. Controller Summary

| Controller | Model knowledge | Learns? | Constraint handling | Role |
|---|---|---|---|---|
| PID | Gravity feedforward only | No | Saturation only | Classical baseline |
| MPC | Nominal model, zero wind | No | Explicit (hard inputs, soft states) | Structured baseline |
| PPO | None | Yes | Reward penalty only | Model-free baseline |
| Hybrid | Nominal model (through MPC) | Residual only | MPC + bounded residual | **Proposed method** |

**Optional extensions (only if time allows; not required):** an LQR baseline, and MPC with a disturbance estimate. The latter would be an ablation testing whether a simple wind estimator closes the same gap the residual does.

---

## 7. Experimental Methodology

### 7.1 Conditions
| Split | Wind | Params | Purpose |
|---|---|---|---|
| Train | light ∪ moderate | r = 0.2 | Training (learned controllers only) |
| ID-test | light ∪ moderate | r = 0.2 | In-distribution evaluation (held-out seeds) |
| OOD-wind | severe | r = 0.2 | Generalization to stronger wind |
| OOD-atmos | moderate | ρ_s, H shifted outside ±20%; anomaly layers stronger | Generalization to a different atmosphere |
| OOD-combined | severe | r ∈ [0.2, 0.4] | Worst-case stress test |
| Calm-nominal | calm | nominal | Sanity check (MPC should be near-ideal) |

### 7.2 Seeds and reproducibility
- **Training seeds:** 10 independent seeds per learned method (minimum 5 if the compute budget requires; see assumptions).
- **Evaluation seeds:** a fixed range kept separate from training seeds (e.g., 100000–100199). That gives 200 episodes per condition per trained model.
- **Common random numbers:** every controller is evaluated on the *same* disturbance realization, initial state and parameter draw for a given evaluation seed. This enables paired statistical tests.
- **Logging:** each run records the config hash, git commit SHA, package versions, seed and wall-clock time in `results/<run_id>/manifest.json`.
- **Determinism tests:** the same seed and config must produce identical trajectories bit-for-bit (CPU, single-thread torch).

### 7.3 Training protocol
- Equal environment-step budget for PPO and the hybrid. The default is 1 × 10⁶ steps, revisited after the pilot.
- Learning curves are evaluated every 25k steps on a fixed validation-seed set. Validation seeds are separate from both training and test seeds.
- Model selection uses the **final checkpoint**, not the best one, to avoid selection bias. Best-checkpoint numbers may be reported separately and labeled as such.

### 7.4 Ablations
1. Residual authority β ∈ {0.05, 0.1, 0.2, 0.5}.
2. MPC horizon N ∈ {10, 20, 30} (standalone MPC and hybrid).
3. Residual observation with vs. without u_MPC and MPC prediction.
4. Near-zero vs. default residual initialization.
5. (Optional) Actuator lag on/off.
6. (Optional) MPC with a simple disturbance estimator.

### 7.5 Pilot phase
A small pilot (3 seeds, reduced budget) is used **only** to tune MPC weights, PID gains, PPO hyperparameters and success thresholds. After the pilot, all settings are frozen and recorded in `docs/FROZEN_CONFIG.md` before the main experiments start.

---

## 8. Evaluation Metrics and Statistical Analysis

### 8.1 Metrics (per episode)
| Metric | Definition |
|---|---|
| Success | Binary soft-touchdown indicator (§4.3) |
| Touchdown position error | \|x\| at touchdown |
| Touchdown speed | ‖**v**‖ at touchdown |
| Touchdown attitude | \|θ\| at touchdown |
| Control effort | Σ ‖u − u_hover‖² Δt |
| Control smoothness | Σ ‖u_k − u_{k−1}‖² |
| Constraint violations | Fraction of steps with \|θ\| > θ_lim, plus a hard-failure indicator |
| Episode time | Time to touchdown |
| Compute cost | Mean and p95 wall-clock time per control step; MPC solve time and fallback count |
| Sample efficiency (training) | Env steps to reach the success threshold; area under the learning curve |

### 8.2 Statistical procedures
- **Aggregation across training seeds:** interquartile mean (IQM) and mean, with **stratified bootstrap 95% confidence intervals** (10,000 resamples), plus probability of improvement (following Agarwal et al., 2021).
- **Paired per-episode comparisons** (enabled by common random numbers):
  - Success: **McNemar's test** (exact).
  - Continuous metrics: **Wilcoxon signed-rank test** with **Cliff's δ** or matched-pairs rank-biserial effect size.
- **Success-rate intervals:** Wilson score intervals.
- **Multiple comparisons:** Holm–Bonferroni across the pre-registered hypothesis family (H1–H4).
- **H4 non-inferiority:** a one-sided test against the 2-percentage-point margin.
- **Generalization gap:** ID metric − OOD metric per seed, compared using a bootstrap CI.
- **Significance level:** α = 0.05, with effect sizes always reported next to p-values.
- **Reporting rule:** every number appears with its CI and n. Failed or null hypotheses are reported in the main results, not hidden.

### 8.3 Threats to validity (documented in the paper)
- Toy physics: results do not transfer to real systems.
- MPC and PID tuning effort may not equal PPO tuning effort. Tuning budgets are documented.
- Reward shaping choices may favor one learned method.
- With 10 seeds, power to detect small differences between seeds is limited.
- The disturbance models are simplified approximations, not validated atmospheric models.

---

## 9. Technology Stack (all free, open-source, CPU-only)

| Purpose | Tool |
|---|---|
| Language | Python 3.11+ (tested on 3.11–3.13) |
| Numerics | NumPy, SciPy |
| Environment API | Gymnasium |
| Optimization | CVXPY with the Clarabel solver |
| RL | PyTorch (CPU wheel), Stable-Baselines3 |
| Data | Pandas (results stored as CSV/Parquet) |
| Plots | Matplotlib |
| Testing | pytest, pytest-cov, Hypothesis (property-based testing) |
| Config | PyYAML |
| Quality | Ruff (lint and format) |
| Dashboard | *Pending approval:* Streamlit (free, runs locally) or a static HTML report generated by Matplotlib |
| CI | *Pending approval:* GitHub Actions (free for public repositories) |

No paid APIs, cloud GPUs, subscriptions or credit cards are needed. All training and evaluation runs on a normal laptop or desktop CPU.

---

## 10. Repository Structure

```
Aero-RLMPC/
├── aero_rlmpc/
│   ├── atmosphere/       density.py, wind.py, gusts.py, turbulence.py
│   ├── dynamics/         model.py, integrators.py, linearize.py, params.py
│   ├── envs/             descent_env.py, scenarios.py, wrappers.py, sensors.py
│   ├── controllers/      base.py, pid.py, mpc.py, ppo.py, residual.py
│   ├── training/         train_ppo.py, train_residual.py, callbacks.py
│   ├── evaluation/       runner.py, metrics.py, statistics.py, manifest.py
│   ├── visualization/    plots.py, trajectories.py, animation.py
│   └── utils/            config.py, seeding.py, logging.py
├── configs/              env/, controllers/, experiments/   (YAML)
├── scripts/              train.py, evaluate.py, run_benchmark.py, make_figures.py
├── tests/                unit/, integration/, regression/
├── dashboard/            app.py (or a static report generator)
├── results/              summaries/ (committed), raw/ (git-ignored)
├── figures/              publication figures (committed)
├── docs/                 SPECIFICATION.md, METHODOLOGY.md, RESULTS.md, FROZEN_CONFIG.md,
│                         COMMIT_PROGRESS.md, references.bib, paper/
├── README.md  LICENSE  pyproject.toml  requirements.txt  .gitignore
```

---

## 11. Testing and Verification Strategy

| Layer | Examples |
|---|---|
| Unit: physics | RK4 convergence order ≈ 4 (step-halving test); energy conservation with drag, thrust and damping off; free-fall analytic solution; density monotone decreasing and positive |
| Unit: disturbances | OU stationary variance ≈ σ² (statistical tolerance); gust shape, peak and zero endpoints; shear-profile monotonicity; seeded determinism |
| Unit: linearization | Analytic Jacobians match central finite differences (rtol 1e-5) |
| Unit: MPC | Feasibility from a sample of initial states; input constraints satisfied; fallback triggers on a forced solver failure; DPP compliance |
| Unit: hybrid | Residual a = 0 ⇒ u = u_MPC exactly; projection keeps u inside the input box |
| Env | `gymnasium.utils.env_checker.check_env`; reset/step determinism; termination conditions |
| Property-based | Hypothesis: random states and inputs never produce NaN or Inf; actions are always inside bounds |
| Integration | Short PPO and residual training smoke tests (≈2k steps) on CPU |
| Regression | Golden-metric tests: fixed-seed PID and MPC rollouts match stored metrics within tolerance |
| Statistics | Bootstrap and tests checked against SciPy and hand-computed references |

**Targets:** ≥ 85% line coverage on `aero_rlmpc/` (excluding training scripts). The full test suite must pass before every commit that touches code.

---

## 12. Compute Budget and Performance Plan

- Expected MPC step time with CVXPY (DPP, compiled once) + Clarabel at N = 20 is about 2–10 ms. This will be measured in M6.
- Hybrid training: about 1 × 10⁶ steps × 10 seeds ≈ 6–25 CPU-hours. Standalone PPO is roughly 5–10× faster.
- **Mitigations if this is too slow:** reduce to 5 × 10⁵ steps, use parallel `SubprocVecEnv` workers, cache CVXPY compilation per worker, or use a shorter horizon. Any change is recorded in `FROZEN_CONFIG.md`.
- **Where to run:** long runs belong on your own computer (overnight). Cloud coding sessions are temporary. Only summarized results and figures are committed; raw logs and checkpoints are git-ignored. Optionally, small final models can be published as release assets.

---

## 13. Safety, Ethics and Scope Limits

- The simulation is non-operational: all units are normalized, there are no real vehicle parameters, and none should be added.
- No controller, gain or policy is intended for or validated on hardware.
- Disturbance models are educational approximations inspired by published models. They are not validated atmospheric data.
- The project contains no weapons, targeting, guidance-to-target or real airspace applications. "Target zone" means only a landing area on simulated ground.
- AI-assistance disclosure is the author's responsibility under the rules of whatever venue receives this work (see §16 notes).

---

## 14. Deliverables

1. Installable Python package `aero_rlmpc`, with `requirements.txt` and `pyproject.toml`.
2. Gymnasium environment with configurable atmosphere, wind and uncertainty.
3. Four controllers: PID, MPC, PPO and Hybrid.
4. Training, evaluation and benchmark scripts driven by YAML configs.
5. Automated test suite with a coverage report.
6. Benchmark results (CSV summaries) and publication-quality figures.
7. Statistical analysis report (`docs/RESULTS.md`).
8. Methodology document and research paper draft (`docs/paper/`).
9. Bibliography (`docs/references.bib`).
10. Results dashboard (Streamlit or static HTML).
11. Professional README, MIT License (pending approval), `.gitignore`.
12. Commit progress tracker (`docs/COMMIT_PROGRESS.md`).

---

## 15. Development Milestones

Commit counts are **planning estimates for a ~300-commit project**, not quotas. Every commit must be a distinct, tested and meaningful change (§16).

| # | Milestone | Key outputs | Est. commits | Exit criterion |
|---|---|---|---|---|
| M0 | Foundation | Spec, README, license, packaging, config/seed utils, tracker | 12 | Package imports; tests run |
| M1 | Atmosphere | Density profile, anomaly layers, parameter sampling | 22 | Density tests pass |
| M2 | Dynamics | Model, RK4, analytic Jacobians, ZOH discretization | 20 | Convergence and Jacobian tests pass |
| M3 | Environment | Gymnasium env, termination, sensors, scenarios | 24 | `check_env` passes; deterministic |
| M4 | Disturbances & uncertainty | Shear, OU turbulence, gusts, randomization, OOD splits | 20 | Statistical tests pass |
| M5 | PID baseline | Cascaded PID, tuning script, frozen gains | 14 | High success rate on calm-nominal |
| M6 | MPC | Linear MPC (DPP + Clarabel), terminal cost, soft constraints, fallback | 34 | Feasibility and constraint tests; timing benchmark |
| M7 | Standalone PPO | SB3 training pipeline, callbacks, checkpoints | 22 | Learns on calm; smoke tests |
| M8 | Hybrid residual | Residual wrapper, near-zero init, training | 26 | a = 0 equivalence test; learns |
| M9 | Evaluation & stats | Runner with common random numbers, metrics, bootstrap/IQM, paired tests | 28 | Statistics tests vs. references |
| M10 | Experiments | Pilot → frozen config → main runs → ablations | 22 | All conditions × seeds complete |
| M11 | Visualization & dashboard | Figures, trajectory animations, dashboard | 22 | Figures reproducible from CSVs |
| M12 | Documentation & paper | Methodology, results, paper draft, bibliography | 20 | Full draft |
| M13 | Hardening & release | Performance, refactors, coverage, final integration, v1.0 tag | 14 | All tests green; v1.0.0 |
| | **Total** | | **300** | |

---

## 16. GitHub Ownership, Contributor Identity and Commit Requirements

Section 16 is **preserved in full as provided by the author**. Its key points:

- **Repository:** https://github.com/Flotrpy/Aero-RLMPC. Primary branch: `main`.
- **Sole contributor and author:** Affan Shaik (GitHub: Flotrpy). No co-authors, bots or AI attribution in commit metadata, contributor lists or project credits.
- **Target:** 300 meaningful Conventional Commits. No empty, spam, duplicate or deliberately broken commits, and no fabricated history.
- **Before every push:** check the branch, working tree, staged diff, identity, tests and remote URL. Never force-push.
- **Progress tracker:** `docs/COMMIT_PROGRESS.md` records totals, per-milestone counts, latest milestone, remaining work and date (EST).

### 16.1 Resolved configuration (verified 2026-12-02)
| Item | Value |
|---|---|
| Existing history | None. The repository was empty (no commits, no contributors), so there were no discrepancies |
| `user.name` | `Affan Shaik` (repository-local config) |
| `user.email` | `100040591+Flotrpy@users.noreply.github.com` (GitHub no-reply address for Flotrpy, chosen by the author) |
| Remote | `https://github.com/Flotrpy/Aero-RLMPC` |
| Branch | `main` (author-approved) |
| Co-author trailers | Disabled per author instruction |
| Review/approval | The author delegated per-commit approval; work proceeds milestone by milestone |

### 16.2 Note
Many science fairs, competitions and journals require a written disclosure of AI-tool assistance in their forms or methods section, even when the repository carries no AI attribution. The author should check the rules of the target venue.

---

## References (initial; full BibTeX in `docs/references.bib`)
- Agarwal, R. et al. (2021). Deep RL at the Edge of the Statistical Precipice. *NeurIPS*.
- Camacho, E. F., & Bordons, C. (2007). *Model Predictive Control*. Springer.
- Diamond, S., & Boyd, S. (2016). CVXPY: A Python-Embedded Modeling Language for Convex Optimization. *JMLR*.
- Goulart, P. J., & Chen, Y. (2024). Clarabel: An Interior-Point Solver for Conic Programs with Quadratic Objectives. arXiv:2405.12762.
- Henderson, P. et al. (2018). Deep Reinforcement Learning that Matters. *AAAI*.
- Johannink, T. et al. (2019). Residual Reinforcement Learning for Robot Control. *ICRA*.
- Peng, X. B. et al. (2018). Sim-to-Real Transfer of Robotic Control with Dynamics Randomization. *ICRA*.
- Raffin, A. et al. (2021). Stable-Baselines3: Reliable Reinforcement Learning Implementations. *JMLR*.
- Rawlings, J. B., Mayne, D. Q., & Diehl, M. (2017). *Model Predictive Control: Theory, Computation, and Design* (2nd ed.). Nob Hill.
- Schulman, J. et al. (2017). Proximal Policy Optimization Algorithms. arXiv:1707.06347.
- Silver, T. et al. (2018). Residual Policy Learning. arXiv:1812.06298.
- Tobin, J. et al. (2017). Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World. *IROS*.
- U.S. Department of Defense (1980). MIL-F-8785C, Flying Qualities of Piloted Airplanes (Dryden turbulence model, cited for model form only).

*All references will be verified against the original sources before the paper draft (M12).*
