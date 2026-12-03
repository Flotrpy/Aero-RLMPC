# Aero-RLMPC — Technical Specification

**Hybrid Model-Predictive and Residual Reinforcement-Learning Control for a Simplified 2D Atmospheric Descent of a Reusable-Rocket-Style Vehicle**

| Field | Value |
|---|---|
| Author | Affan Shaik (GitHub: Flotrpy) |
| Repository | https://github.com/Flotrpy/Aero-RLMPC |
| Version | **v1.0, approved and frozen (2026-12-02, EST).** Changes after this point require an explicit author decision recorded in Part II §J |
| Date | 2026-12-02 (EST) |
| Budget | $0: CPU-only, free and open-source tools, no paid APIs, subscriptions, cloud services or API keys |

> **Scope statement.** Aero-RLMPC is an **educational, non-deployable research simulation**. It uses **normalized, dimensionless toy physics**, **synthetic atmospheric conditions**, **abstract disturbances** and **normalized control outputs**. No parameter, threshold, controller gain or trained policy represents a real vehicle, and none may be used as flight-control guidance. The project studies *control methodology* (model predictive control, PPO and residual RL), not the engineering of real launch or landing systems.

---

## Part I — Specification (Sections 1–16)

---

## 1. Project Overview

### 1.1 Concept
A rigid body loosely inspired by a reusable rocket stage descends through a synthetic 2D atmosphere toward a target landing pad. The vehicle has a single main thrust along its body axis and an abstract attitude actuator. It must arrive upright, slowly and on the pad, despite four sources of trouble:
- altitude-dependent normalized density
- wind shear, turbulence and gusts
- parameter uncertainty
- sensor noise

### 1.2 Why a hybrid controller
- **Model-based predictive control** handles constraints explicitly and is interpretable. Its performance depends on how accurate its internal model is.
- **Model-free reinforcement learning (PPO)** can learn to compensate for unmodeled effects. It needs many samples, offers no explicit constraint handling, and may generalize poorly outside its training conditions.
- **Residual RL** learns a *bounded correction* on top of a structured controller. It is meant to combine the structure of the base controller with learned compensation.

Whether this combination actually helps here is an **open empirical question**. This project tests it and does not assume the answer.

### 1.3 Non-goals
This project does not model a fixed-wing aircraft or a quadrotor. It uses no real vehicle data, aerodynamic tables, engine data or mission profiles. It does not deploy to hardware.

---

## 2. Research Question, Objectives and Hypotheses

### 2.1 Research question
> **"Can combining a model-based predictive controller with a residual reinforcement-learning policy improve robustness and consistency in a simulated descent environment under uncertain atmospheric conditions?"**

The two key words are defined so they can be measured:
- **Robustness:** how well performance holds up from in-distribution (ID) test conditions to held-out (OOD) atmospheric and disturbance conditions. Measured by success rate and touchdown errors, and by the ID→OOD drop.
- **Consistency:** how much outcomes vary. Measured by the across-episode standard deviation, the interquartile range of touchdown errors, and the across-training-seed variability of learned controllers.

### 2.2 Objectives
- **O1.** Build a reproducible, configurable 2D descent simulator with synthetic density, wind and uncertainty models.
- **O2.** Implement four main controllers behind a common interface:
  1. a simple baseline controller
  2. an MPC-inspired model-based controller
  3. a standalone PPO controller
  4. a hybrid MPC + residual PPO controller
- **O3.** Measure performance, robustness, consistency, constraint adherence, sample efficiency and computational cost under identical, seeded test conditions.
- **O4.** Report results honestly: mean, SD and confidence intervals, and appropriate statistical tests, including null or negative results.

### 2.3 Hypotheses (pre-registered before experiments)
The hypotheses state *what is tested*, not what is expected to win. All tests are **two-sided**, so the experiment can show the hybrid better, worse or equivalent.

| ID | Hypothesis (alternative) | Null | Primary metric |
|---|---|---|---|
| H1 | Hybrid and MPC-inspired success rates differ | No difference | Success rate (ID-test, OOD-wind) |
| H2 | Hybrid and PPO differ in ID→OOD degradation | No difference | Primary: Δ success rate (all episodes). Secondary: Δ touchdown error (conditional on touchdown) |
| H3 | Hybrid and PPO differ in env steps needed to reach the success threshold | No difference | Steps-to-threshold, learning-curve AUC |
| H4 | Hybrid and MPC-inspired differ in outcome consistency | No difference | Primary: SD and IQR of terminal miss distance and terminal speed (all episodes). Secondary: SD and IQR of touchdown errors (conditional on touchdown) |
| H5 | Hybrid's episode-level constraint-violation rate is not worse than MPC-inspired's by more than a margin δ_NI | Hybrid is worse by at least δ_NI | Violation rate (non-inferiority; δ_NI must be justified before use, §9.2.6; otherwise H5 is reported descriptively only) |

### 2.4 Established methods vs. proposed contributions

| Established, cited, not claimed as new | Proposed contribution of this project |
|---|---|
| Model predictive control (Rawlings, Mayne & Diehl, 2017) | An open, CPU-only, reproducible **educational testbed** for hybrid MPC + residual-RL control in a synthetic 2D descent setting |
| PPO (Schulman et al., 2017) | A **controlled four-way comparison** (baseline / MPC-inspired / PPO / hybrid) on **identical seeded test conditions** |
| Residual policy learning (Silver et al., 2018; Johannink et al., 2019) | An **ID vs. held-out generalization protocol** over synthetic wind, density and parameter shifts |
| Blending MPC and RL outputs with a scaled residual (Jeon et al., 2025) | **Ablations** of residual authority, MPC horizon, residual observations and initialization |
| Domain randomization (Tobin et al., 2017; Peng et al., 2018) | **Sensitivity analysis** of the provisional physics and landing thresholds |
| Dryden-style first-order turbulence filtering, 1−cosine discrete gusts, power-law shear, exponential atmosphere. MIL-F-8785C is cited **only as a source for the mathematical form** of Dryden-type turbulence filters | A **simplified, normalized combination** of these as an *educational* disturbance model, explicitly not a validated atmospheric model |
| Statistical evaluation of RL (Henderson et al., 2018; Agarwal et al., 2021) | A pre-registered statistics plan applied to the comparison above |

### 2.5 How the two primary references are used
- **Silver et al. (2018), *Residual Policy Learning*** (arXiv:1812.06298). This is the methodological basis for learning a residual on top of an existing controller: π(s) = π_base(s) + f_θ(s), with the residual's last layer initialized to zero so learning starts from base-controller behavior. Their experiments are **simulated robotic manipulation tasks in MuJoCo**. Some of their base controllers were MPC-style; others were hand-designed reactive policies.
- **Jeon, Lee, Hong & Kim (2025), *Residual MPC: Blending Reinforcement Learning with GPU-Parallelized Model Predictive Control*** (arXiv:2510.12717, preprint). This is the methodological inspiration for blending an MPC's output with a policy output scaled by a factor λ, and for comparing against standalone MPC and end-to-end RL under the same rewards. Their domain is **humanoid robot locomotion**, with GPU-parallelized MPC in IsaacGym simulation and hardware validation.
- **Boundary:** neither paper provides evidence about atmospheric descent. They support the *method*, not any expected *result* in this project. Aero-RLMPC solves its MPC on the CPU and does not use GPU parallelization.

---

## 3. System Architecture

```
 Config (YAML) + episode seed ──▶ SeedSequence ──┬──▶ Atmosphere (density profile, anomalies)
                                                 ├──▶ Wind (shear + turbulence + gusts)
                                                 ├──▶ Uncertainty (true params, noise draws)
                                                 └──▶ Initial-state sampler
                                                              │
                ┌─────────────────────────────────────────────▼───────────────────┐
                │ DescentEnv (Gymnasium): plant = 2D rigid body, RK4, true params │
                │   sensors: o_k = s_k + η_k        actuator: saturation (+lag)   │
                └───────────────┬─────────────────────────────▲───────────────────┘
                                │ o_k                         │ u_k ∈ normalized box
                ┌───────────────▼─────────────────────────────┴───────────────────┐
                │ Controller interface: reset(seed) · act(o) → (u, info)          │
                │  Baseline (cascaded PD/PID)                                     │
                │  MPC-inspired (nominal model, linearized QP, CVXPY + Clarabel)  │
                │  PPO (Stable-Baselines3, PyTorch CPU)                           │
                │  Hybrid: u = clip(u_MPC + β ⊙ a_RL)                             │
                └───────────────┬─────────────────────────────────────────────────┘
                                │ per-step + per-episode logs, manifest
                ┌───────────────▼─────────────────────────────────────────────────┐
                │ Evaluation runner (paired seeds) → metrics → statistics → CSV   │
                │ → figures (Matplotlib) → Streamlit dashboard / static report    │
                └─────────────────────────────────────────────────────────────────┘
```

### 3.1 Design principles
1. **One physics implementation.** The plant and the MPC's prediction model share code. The plant uses true, randomized parameters; the MPC uses nominal parameters. That difference is the intended source of model mismatch.
2. **Common controller interface.** All controllers produce normalized actions and return diagnostics (solve time, fallback flags, residual magnitude).
3. **Determinism.** Every random source draws from a `numpy.random.Generator` spawned from one episode seed.
4. **Configuration-driven.** Every physics value, threshold, controller setting and experiment definition lives in versioned YAML.
5. **Separation of concerns.** Physics, environment, controllers, training, evaluation, statistics, visualization and dashboard are independent modules with tests.

---

## 4. Simulation Environment

### 4.1 Units and normalization
All quantities are dimensionless:
- characteristic length L = 1
- normalized gravity g = 1, normalized mass m = 1
- characteristic speed √(gL) = 1, characteristic time √(L/g) = 1
- control period Δt = 0.05, plant integration sub-step Δt/4

### 4.2 State, actions, observations
- **State:** s = [x, z, vₓ, v_z, θ, ω]ᵀ. Here x is horizontal offset from the pad center, z is altitude above the pad, θ is tilt from vertical and ω is angular rate.
- **Normalized actions:** u = [u_T, u_τ]ᵀ with u_T ∈ [0, 1] (throttle) and u_τ ∈ [−1, 1] (abstract attitude command). The physical-model mapping is T = T_max · u_T and τ = τ_max · u_τ.
- **Observation:** o = s + η, with η ~ 𝒩(0, diag(σ_obs²)), plus normalized time-to-go. Wind and true parameters are **not** observed.

### 4.3 Episode definition
- **Initial state** is sampled uniformly:
  - x₀ ∈ [−0.5, 0.5], z₀ ∈ [1.8, 2.2]
  - vₓ₀ ∈ [−0.1, 0.1], v_z₀ ∈ [−0.6, −0.4]
  - θ₀ ∈ [−0.1, 0.1], ω₀ = 0
- **Soft landing (success)** happens when the vehicle reaches z ≤ 0 with all of these true:
  - |x| ≤ d_pad
  - ‖v‖ ≤ v_soft
  - |θ| ≤ θ_land
  - |ω| ≤ ω_land
- **Failure:** touchdown that violates any success condition; |θ| > θ_max; |x| > x_bound; or t > t_max.

### 4.4 Provisional simulation parameters
**These are not validated physical limits or engineering specifications.** They are provisional values chosen to make an interesting, solvable educational control problem. All of them are configurable in `configs/env/default.yaml`, and all are covered by the sensitivity analysis in §8.6.

| Parameter | Provisional value | Rationale |
|---|---|---|
| T_max (normalized thrust-to-weight) | 2.0 | Must be above 1 to decelerate. 2.0 leaves margin for gust rejection while keeping thrust saturation relevant to control. |
| v_soft (touchdown speed threshold) | 0.10 | 10% of the characteristic speed. Strict enough to require active braking, loose enough to be reachable under moderate disturbances. |
| d_pad (max pad miss distance) | 0.05 | 5% of the characteristic length, i.e. 10% of the largest initial offset. Requires active lateral correction. |
| θ_land / ω_land | 0.15 / 0.3 | Requires a near-upright arrival. |
| τ_max | 0.5 | Gives finite attitude authority so tilt dynamics matter. |
| θ_max / x_bound / t_max | 0.8 / 2.5 / 20 | Failure bounds that end hopeless episodes. |
| Nominal p = (m, I, k_D, c_ω, ρ_s, H) | (1, 1, 0.3, 0.2, 1, 1) | Toy values chosen so drag is noticeable but does not dominate. |

Thresholds may be adjusted **once, during the pilot phase only** (§8.5), and are then frozen in `docs/FROZEN_CONFIG.md`.

---

## 5. Mathematical Foundations

### 5.1 Plant dynamics (normalized)
Relative air velocity: **v**_rel = **v** − **w**(z, t)

Normalized density, combining an exponential profile with synthetic anomaly layers:
ρ(z) = ρ_s · exp(−z/H) · (1 + Σⱼ aⱼ · exp(−(z − zⱼ)² / (2σⱼ²))), clipped so that ρ ≥ ρ_min > 0

Quadratic drag with a lumped coefficient:
**a**_D = −k_D · ρ(z) · ‖**v**_rel‖ · **v**_rel

Equations of motion (thrust acts along the body axis):
- ẍ = (T/m) sin θ + a_D,x
- z̈ = (T/m) cos θ − g + a_D,z
- θ̇ = ω
- ω̇ = τ/I − c_ω ω

Integration uses classical RK4 with zero-order-hold actions. Mass is held constant; this simplification is documented in the limitations (§15).

### 5.2 Synthetic wind (abstract, normalized)
**w**(z, t) = **w**_shear(z) + **w**_turb(t) + **w**_gust(t)

- **Power-law shear:** w_shear,x = W̄ · (max(z, z_min)/z_ref)^α
- **Dryden-inspired turbulence**, simplified to a first-order Ornstein–Uhlenbeck filter per axis:
  w[k+1] = e^(−Δt/τ_c) · w[k] + σ_w · √(1 − e^(−2Δt/τ_c)) · ξ_k, with ξ_k ~ 𝒩(0, 1)
  The stationary variance σ_w² is verified by tests. The vertical component uses σ_w,z = 0.5 · σ_w,x.
  *Citation scope:* MIL-F-8785C [R10] is cited only as a possible source for the **mathematical form** of a first-order Dryden-type filter. It does **not** validate this project's synthetic atmosphere, its parameter values, or any vehicle model. All σ_w, τ_c and other wind values here are normalized, chosen for the educational problem, and unvalidated.
- **1−cosine discrete gust:** w_g(t) = (A/2) · (1 − cos(π(t − t_g)/d_g)) for t ∈ [t_g, t_g + 2d_g]. Onset t_g, amplitude A and duration d_g are random.

| Wind level | W̄ | σ_w | Gust amplitude A | Used in |
|---|---|---|---|---|
| calm | 0 | 0 | 0 | Sanity check |
| light | U[0, 0.1] | 0.02 | 0 | Train / ID-test |
| moderate | U[0, 0.2] | 0.05 | U[0, 0.15] | Train / ID-test |
| severe | U[0.2, 0.35] | 0.10 | U[0.15, 0.30] | Held-out (OOD) only |

### 5.3 Uncertainty
- **Parametric:** p = p_nom · (1 + δ) for p ∈ {m, I, k_D, c_ω, ρ_s, H}, with δ ~ U[−r, r]. Training uses r = 0.2. Held-out conditions use |δ| ∈ [0.2, 0.4], which lies outside the training range.
- **Sensor noise:** σ_obs is 1% of each state's nominal scale (configurable).
- **Actuation:** saturation always applies. An optional first-order lag with time constant τ_a is an ablation and is off by default.

### 5.4 Linearization and discretization (for the MPC-inspired controller)
At each step the controller linearizes the nominal model (p_nom, w = 0, no anomalies) about (ŝ_k, u_{k−1}). Jacobians are analytic and verified against finite differences in tests. The model is discretized with a zero-order hold via the matrix exponential of the augmented system (`scipy.linalg.expm`):
s_{i+1} ≈ A_k s_i + B_k u_i + c_k

### 5.5 MPC-inspired optimal-control problem
minimize over u₀…u_{N−1}, s₀…s_N, ε ≥ 0:
 Σᵢ [ ‖sᵢ − s_ref,i‖²_Q + ‖uᵢ − u_hover‖²_R + ‖uᵢ − uᵢ₋₁‖²_{R_Δ} ] + ‖s_N − s_ref,N‖²_P + λ_ε · 1ᵀε

subject to:
- s₀ = ŝ_k and s_{i+1} = A_k sᵢ + B_k uᵢ + c_k
- uᵢ inside the normalized action box (hard constraint)
- |θᵢ| ≤ θ_lim + ε_θ,i and zᵢ ≥ −ε_z,i (soft constraints)

Further details:
- **Reference descent profile:** x_ref = 0, v_z,ref(z) = −max(v_min, κz), θ_ref = 0.
- **Terminal weight P** comes from the discrete algebraic Riccati equation at hover (`scipy.linalg.solve_discrete_are`).
- **Defaults:** N = 20. Weights are tuned once during the pilot under calm, nominal conditions, then frozen.
- **Why "MPC-inspired":** it solves **one convex QP per step on a linearization**, in the spirit of real-time-iteration schemes. It is not a full nonlinear MPC, and it does not know the wind or the true parameters.
- **Implementation:** CVXPY with `cp.Parameter`s (DPP-compliant, compiled once per process), solved with **Clarabel**.
- **Fallback chain:** solver failure → shifted previous plan → baseline controller. Every fallback is logged and reported.

### 5.6 Shared reward (used for both PPO and the hybrid)
r_k = −w_x|x| − w_v‖**v** − **v**_ref(z)‖ − w_θ|θ| − w_u‖u − u_hover‖² − w_c · 𝟙[soft-constraint violation]

Terminal terms: +R_succ on a soft landing, −R_fail on failure, plus a shaped touchdown-quality term. Reward weights are fixed in config and reported. **Evaluation uses only the task metrics in §9, never the reward.**

---

## 6. Controller Designs

### 6.1 Main controllers (required)

| # | Controller | Model knowledge | Learns | Constraint handling |
|---|---|---|---|---|
| C1 | **Simple baseline:** cascaded PD/PID | Gravity feedforward | No | Saturation only |
| C2 | **MPC-inspired controller** | Nominal model, assumes zero wind | No | Hard action box, soft state limits |
| C3 | **Standalone PPO** | None | Yes | Reward penalties only |
| C4 | **Hybrid MPC + residual PPO** | Nominal model (through C2) | Residual only | C2 + bounded residual |

**C1, simple baseline:**
- Outer loop: PD on (x, vₓ) produces a saturated desired tilt θ_des. PID with anti-windup on (z, v_z − v_z,ref(z)) produces throttle, with gravity feedforward.
- Inner loop: PD on (θ − θ_des, ω) produces u_τ.
- Gains are tuned by a documented grid search on calm, nominal conditions with fixed seeds, then frozen.

**C2, MPC-inspired controller:** see §5.5.

**C3, standalone PPO:**
- Stable-Baselines3 PPO with an MLP policy and value network (2×64, tanh).
- Observations are normalized with `VecNormalize`.
- The action a ∈ [−1, 1]² is mapped affinely to the normalized action box.
- Hyperparameters start from SB3 / RL-Zoo defaults, receive limited, documented tuning in the pilot only, and are then frozen.

**C4, hybrid MPC + residual PPO (proposed architecture):**

u_k = clip_U( u_base,k + β ⊙ a_k ), with a_k = clip(π_θ(o_res,k), −1, 1)

**C4.1 What is corrected.** The residual corrects the **normalized output of the MPC-inspired controller (C2)** (author decision, 2026-12-02). This is an output-level residual, in the same family as Silver et al. (2018) [R3] and the output blending of Jeon et al. (2025) [R5]. Both are robotics-domain methodological sources.

**C4.2 Residual action dimensions and bounds.**

| Channel | Base action range | Residual component | Policy output bound | Scaled residual bound |
|---|---|---|---|---|
| Throttle u_T | [0, 1] | a_T | a_T ∈ [−1, 1] | \|β_T · a_T\| ≤ β_T |
| Attitude u_τ | [−1, 1] | a_τ | a_τ ∈ [−1, 1] | \|β_τ · a_τ\| ≤ β_τ |

- The residual is **2-dimensional**, one component per normalized action channel. β = (β_T, β_τ) is a fixed, non-learned per-channel scale.
- β is expressed as a fraction ρ_β of each channel's range: β_T = ρ_β · 1 and β_τ = ρ_β · 2. The default ρ_β = 0.2 gives β_T = 0.2 and β_τ = 0.4.
- SB3 PPO samples Gaussian actions. The raw sample is explicitly clipped to [−1, 1] **before** scaling, so |a_i| ≤ 1 and the scaled correction is bounded by β_i by construction, independent of the policy's output.

**C4.3 Order of operations (per control step).**
1. **Observe:** receive o_k.
2. **Base action:** the MPC-inspired controller computes u_MPC,k.
3. **Base validation:** check that u_MPC,k is finite and inside the action box. If the solver failed or the output is invalid, apply the fallback chain (§5.5: shifted previous plan → C1 baseline). The validated result is **u_base,k**, and a flag records whether a fallback was used.
4. **Residual:** compute o_res,k (which includes u_base,k), then a_k = clip(π_θ(o_res,k), −1, 1).
5. **Combine:** u_raw,k = u_base,k + β ⊙ a_k.
6. **Output validation:** u_k = clip_U(u_raw,k), i.e. projection onto the normalized action box. If u_k is non-finite, use u_base,k instead and log the event.
7. **Log:** u_base,k, a_k, β ⊙ a_k, whether the output clip was active, and fallback flags.

So the residual is applied **after** base-output validation and **before** final output validation. The final clip guarantees only that the action stays inside the box. It does **not** guarantee that state constraints are met.

**C4.4 Residual observation.** o_res = [normalized ŝ, u_base,k, MPC one-step prediction ŝ_{k+1|k}, normalized time-to-go]. If a fallback was used, the prediction comes from the nominal model applied to u_base,k, and the fallback flag is appended as an extra binary input.

**C4.5 Zero initialization.**
- The weights and bias of the final layer of the policy-mean head are set to **0**, so the deterministic initial output is a = 0 exactly and u_k = u_base,k. This follows Silver et al. (2018) [R3].
- The value network uses SB3's default initialization.
- The initial policy log-standard-deviation is set to log σ₀ (default σ₀ = 0.1, a pilot hyperparameter). As a result, *stochastic* training actions vary around the base action from the start, while *deterministic* evaluation at initialization reproduces C2 exactly. A unit test checks the deterministic equality.
- All evaluations of C3 and C4 use deterministic actions (the policy mean).

**C4.6 How β is selected.**
1. **A priori default:** ρ_β = 0.2. It is chosen to be large enough to matter and small enough that MPC remains the dominant term. It is not derived from either reference.
2. **Pilot selection:** candidates ρ_β ∈ {0.05, 0.1, 0.2, 0.5} are trained in the pilot (3 seeds, reduced budget). The value is chosen **using the validation split only** by a pre-specified rule: highest validation success rate, with ties within 1 Wilson-CI half-width broken by the smaller ρ_β, i.e. the more conservative residual.
3. **Freeze:** the selected value is recorded in `FROZEN_CONFIG.md` before the main experiments. Test splits are never used for selection.
4. **Ablation:** all candidate values are reported on the test splits as exploratory results (§8.4).

**C4.7 Other settings.**
- **Training:** budget, reward, seeds and PPO hyperparameter-tuning budget are the same as C3.
- **Safety caveat:** bounded residuals plus output clipping keep actions inside the box. There is **no formal state-constraint, stability or recursive-feasibility guarantee**. This is stated explicitly as a limitation.

### 6.2 Optional controllers (only after C1–C4 work end to end)
- **C5, LQR baseline:** infinite-horizon LQR at hover, reusing the §5.4 linearization.
- **C6, MPC-inspired controller with disturbance estimation:** C2 plus a simple estimator (for example, a low-pass filter on the acceleration residual) feeding an estimated wind into the prediction model.

Rule (author decision, 2026-12-02): optional controllers are started only after the four main controllers (C1–C4) are complete, or their main experiments are safely underway. They never block the main four-way comparison.

---

## 7. Training and Compute Plan

### 7.1 Target and fallback
- **Target:** 1,000,000 environment steps × 10 seeds for C4, with the same budget for C3.
- **Fallback:** 500,000 steps or 5 seeds (or both) if measured throughput makes the target impractical.
- **Reporting rule:** the actual steps and seeds completed are always reported. Incomplete runs are labeled as incomplete. No result is extrapolated or fabricated.

### 7.2 Procedure before committing to long runs
1. **Throughput benchmark.** `scripts/benchmark_throughput.py` measures environment steps per second for each controller (C1/C2 rollouts, C3/C4 training), along with per-step MPC solve time (mean and p95). Hardware and package versions are recorded in `results/benchmarks/throughput.json`.
2. **Runtime estimate.** Estimated hours = steps × seeds × conditions ÷ (measured steps per second × parallel workers) ÷ 3600. The estimate is written into `docs/COMPUTE_BUDGET.md` together with the decision (target or fallback).
3. **Pilot.** 3 seeds × 100k steps to tune settings and catch bugs (§8.5). Pilot results are never mixed with main results.
4. **Decision.** Target or fallback, recorded *before* the main runs start.

### 7.3 Checkpointing, metadata and resumption
- Checkpoints are saved every 50k steps. Each checkpoint contains:
  - the SB3 model (policy, value network and optimizer state)
  - `VecNormalize` statistics
  - RNG states
  - the step counter
- Every run directory holds `manifest.json` with: config hash, git commit SHA, seed, package versions, CPU info, start and end times, steps completed and status (`running` / `completed` / `interrupted`).
- `scripts/train.py --resume <run_dir>` continues from the latest checkpoint. A test confirms that a resumed run continues the step counter and keeps the normalization statistics.
- Raw checkpoints and logs are git-ignored. Small final models and summary CSVs may be committed or attached to a GitHub release.

### 7.4 Hardware
Everything runs on a normal CPU (Windows, macOS or Linux). PyTorch uses the CPU wheel by default. A CUDA GPU may be used optionally, but it is never required, and the reported results state which device was used. Long training runs are meant to happen on the author's own computer; temporary cloud coding sessions are not used for multi-hour runs.

---

## 8. Experimental Methodology

### 8.1 Environment splits (training and test are separate)
| Split | Wind levels | Parameter range | Seeds | Purpose |
|---|---|---|---|---|
| Train | light ∪ moderate | \|δ\| ≤ 0.2 | Training streams | C3 and C4 training only |
| Validation | light ∪ moderate | \|δ\| ≤ 0.2 | 50000–50049 | Learning curves only |
| ID-test | light ∪ moderate | \|δ\| ≤ 0.2 | 100000–100199 | In-distribution evaluation |
| OOD-wind (held-out) | severe | \|δ\| ≤ 0.2 | 200000–200199 | Stronger wind |
| OOD-atmos (held-out) | moderate | ρ_s, H with \|δ\| ∈ [0.2, 0.4]; stronger anomaly layers | 300000–300199 | Different atmosphere |
| OOD-combined (held-out) | severe | All params \|δ\| ∈ [0.2, 0.4] | 400000–400199 | Stress test |
| Calm-nominal | calm | δ = 0 | 500000–500049 | Sanity check |

Training seeds for learned controllers are 0–9. Every seed range is fixed in config and recorded in each manifest.

### 8.2 Identical test conditions
For a given evaluation seed, **every controller faces exactly the same** initial state, true parameters, wind realization, gust timing and sensor-noise sequence. These are common random numbers, generated by independent `SeedSequence` child streams per random source. This makes paired statistical comparisons possible and removes luck-of-the-draw differences.

### 8.3 Main experiment
- 4 controllers × 6 test splits × 200 episodes.
- Learned controllers (C3, C4) are evaluated **for each training seed**: 10 × 200 episodes per split, or 5 × 200 under the fallback.
- **Action mode:** learned controllers are evaluated with deterministic (mean) actions.
- **Model selection:** the final checkpoint is the primary result, to avoid selection bias. Best-on-validation results may be reported separately and labeled as such.

### 8.4 Ablations (run when computationally practical; prioritized in this order)
1. Residual scale ρ_β ∈ {0.05, 0.1, 0.2, 0.5} (β = ρ_β × channel range; all candidates reported, selection per §6.1 C4.6)
2. Residual observation with vs. without u_MPC and the MPC prediction
3. Zero-initialized vs. default-initialized residual layer
4. MPC horizon N ∈ {10, 20, 30} (C2 and C4)
5. Actuator lag on/off
6. *(Optional)* C6 disturbance estimation as an alternative way to close the model gap

Ablations may use the fallback budget (for example, 3–5 seeds × 500k steps). Their budgets are always reported.

### 8.5 Pilot phase
3 seeds at reduced budget, used only to tune C1 gains, C2 weights, C3/C4 hyperparameters and (once) the provisional thresholds. Afterwards everything is frozen in `docs/FROZEN_CONFIG.md` and committed **before** the main experiments run.

### 8.6 Sensitivity analysis of provisional parameters
- **Landing thresholds:** re-score the saved touchdown states from the main experiment under v_soft ∈ {0.05, 0.10, 0.20} and d_pad ∈ {0.025, 0.05, 0.10}. No re-simulation is needed. The report shows whether controller rankings change.
- **Thrust authority:** evaluate the frozen controllers, without retraining, at T_max ∈ {1.5, 2.0, 2.5} on ID-test seeds. This measures robustness to an actuator-authority mismatch.
- **Drag and density scale:** k_D and ρ_s sweeps on ID-test seeds.

---

## 9. Evaluation Metrics and Statistical Analysis

### 9.1 Per-episode metrics
| Metric | Definition |
|---|---|
| Success | Soft-landing indicator (§4.3). **Primary; all episodes** |
| Failure category | Hard touchdown / tilt limit / out of bounds / timeout. **Primary; all episodes** |
| Terminal miss distance | \|x\| at episode termination, whatever the reason. **Primary; all episodes** |
| Terminal speed | ‖**v**‖ at episode termination, whatever the reason. **Primary; all episodes** |
| Pad miss distance | \|x\| at touchdown. **Secondary; conditional on touchdown** |
| Touchdown speed | ‖**v**‖ at touchdown, plus vₓ and v_z separately. **Secondary; conditional on touchdown** |
| Touchdown attitude | \|θ\|, \|ω\| at touchdown. **Secondary; conditional on touchdown** |
| Position / velocity tracking error | RMS of x and **v** − **v**_ref over the episode |
| Normalized control effort | Σ‖u − u_hover‖² Δt |
| Control smoothness | Σ‖u_k − u_{k−1}‖² |
| Constraint violations | Fraction of steps with \|θ\| > θ_lim; failure-type breakdown |
| Residual usage (C4) | Mean \|β ⊙ a\| and fraction of steps at the bound |
| Compute cost | Wall-clock per control step (mean, p95); MPC solve time; fallback count |
| Training efficiency (C3, C4) | Steps to reach the success threshold; learning-curve AUC; wall-clock training time |

### 9.2 Statistics

#### 9.2.1 Units of analysis (hierarchy)
The data are hierarchical, and every analysis states which level it uses.

| Level | Unit | Independent? | Applies to |
|---|---|---|---|
| L1 | **Independent training seed** (one separately trained policy) | Yes, between seeds | C3, C4 (learned controllers) |
| L2 | **Evaluation episode** (one matched test condition) | Episodes are independent draws of test conditions, but the same episode is shared by all controllers (paired) | All controllers |

- **Non-learned controllers (C1, C2)** are deterministic functions of the test condition. Their only source of variation is the episode, so the episode is the correct unit.
- **Learned controllers (C3, C4)** vary at both levels. Any claim about the *method* (e.g., "residual PPO on top of MPC") must account for variation **between independently trained policies**. Thousands of evaluation episodes are never treated as thousands of independent training runs.
- Conditional on one trained policy, episode-level results describe *that* policy only. They are reported per seed, as descriptive results.

#### 9.2.2 Descriptive statistics
For every metric: mean, standard deviation, median and IQR. Learned controllers additionally get the **across-seed** mean ± SD of per-seed means, reported next to the across-episode spread. Success rates come with **Wilson 95% CIs** [R17] (episode level; per seed for learned controllers).

#### 9.2.3 Confidence intervals that respect the hierarchy
- **C1 vs. C2 (no training seeds):** paired bootstrap over evaluation episodes (10,000 resamples). The same resampled episode indices are used for both controllers.
- **Learned controllers, primary method (seed-level bootstrap):**
  1. Compute each seed's per-seed mean metric over its 200 matched episodes.
  2. Resample **seeds** with replacement, stratified by split as in Agarwal et al. (2021) [R9].
  3. Report mean and IQM with 95% CIs.
  Per-seed means average 200 episodes, so they are precise. The between-seed variance is the dominant, method-relevant uncertainty.
- **Learned controllers, sensitivity analysis (two-stage hierarchical bootstrap)** [R19, R21]:
  1. Resample seeds with replacement.
  2. Within each resampled seed, resample episodes with replacement, using the **same episode indices** for every controller in a comparison so pairing is preserved.
  This is a **hierarchical sensitivity analysis**: it checks whether conclusions change when episode-level resampling variation is added to seed-level variation. It is not claimed to be conservative or to bound the true variance in either direction, because no such guarantee holds in general. If it disagrees materially with the primary interval, both are reported and the disagreement is discussed.
- **Learned vs. non-learned (C4 vs. C2, C3 vs. C2):**
  1. Compute the paired per-seed difference d_s = metric(C4, seed s) − metric(C2) on the identical 200 episodes.
  2. Inference is across seeds on {d_s}: bootstrap CI over seeds, plus an exact sign-flip permutation test or Wilcoxon signed-rank test across seeds.
- **Learned vs. learned (C4 vs. C3):** training seeds of different methods are **not** naturally paired, so they are treated as two independent groups of seeds. Both groups are evaluated on the identical episode set, and the CI comes from a bootstrap of the difference in seed-level means (resampling seeds independently within each group). The test is a two-sided Mann–Whitney U test across seeds. Welch's t-test is reported as a sensitivity check.
- **Small-seed caveat:** with 5 seeds (the fallback), an exact two-sided seed-level rank test cannot reach p < 0.05: the minimum attainable p is 0.0625 for the signed-rank test and 0.0079 for a 5-vs-5 Mann–Whitney U test. Paired seed-level comparisons are therefore reported as **estimates with CIs**, and the limitation is stated. This is one more reason the 10-seed target is preferred.

#### 9.2.4 Paired binary outcomes (success, episode-level violation)
- **McNemar's exact test** [R15] (exact binomial on discordant pairs) for:
  - C1 vs. C2, at the episode level
  - each learned seed vs. C2 or C1, at the episode level, reported **per seed** (conditional on that policy, descriptive)
- Method-level claims for learned controllers use the seed-level procedures in §9.2.3 applied to per-seed success rates. The number of discordant pairs is always reported.

#### 9.2.5 Paired continuous outcomes: estimands, assumptions, zeros and ties

**Primary procedure follows the estimand.** For each continuous metric, the estimand is pre-specified in `FROZEN_CONFIG.md` before the main experiments, and the primary procedure is the one that targets it:

| Estimand | Primary procedure | Key assumptions | Sensitivity analyses |
|---|---|---|---|
| **Mean paired difference** (default for all-episode continuous metrics, consistent with mean ± SD reporting) | Paired mean difference with paired bootstrap 95% CI. Test: paired sign-flip permutation test of the mean difference (exact or Monte Carlo) | Exchangeability of signs under the null of no paired effect; independent episodes | Paired t-test; Wilcoxon signed-rank (Pratt); trimmed-mean difference |
| **Location shift / pseudo-median** (used when a metric is pre-specified as heavy-tailed) | Wilcoxon signed-rank test with Hodges–Lehmann estimate and CI | Independent episodes; interval-scale differences; symmetry of differences about their center for a pseudo-median interpretation | Sign test (median of differences); permutation test of the mean |
| **Median of paired differences** | Exact sign test with a CI for the median difference | Independent episodes | Wilcoxon signed-rank (Pratt) |

- **Assumption checks:** for every paired continuous comparison, a histogram or Q–Q plot of the paired differences is produced, and its skewness and tail behavior are reported. If an assumption of the primary procedure appears violated, the result is still reported as pre-specified, the violation is stated, and the sensitivity analyses are given equal prominence. The primary procedure is **not** switched after seeing the data.
- **Zeros and ties (documented, not used as a switching rule):**
  - The **proportion of zero paired differences** and the number of tied absolute differences are reported for every comparison.
  - Wilcoxon procedures handle zeros with **Pratt's method** [R20] (`scipy.stats.wilcoxon(..., zero_method="pratt")`), and ties with mid-ranks plus the tie-corrected variance (or exact or permutation null distributions where available).
  - Sensitivity analyses: `zero_method="wilcox"` (discard zeros) and `zero_method="zsplit"`.
  - Sign tests drop zeros, and the number dropped is reported.
  - Permutation tests of the mean need no special zero handling. Zero differences contribute nothing to the statistic and stay in n.
  - Discrete or count metrics (e.g., number of violation steps) are pre-assigned to the mean-difference or median estimand by their definition. They are not reassigned based on the observed zero proportion.
- **Effect sizes:** paired mean difference with CI (mean estimand); Hodges–Lehmann estimate with CI and matched-pairs rank-biserial correlation (location estimand); median difference with CI (median estimand).

**Touchdown-conditional metrics (secondary).**
- Pad miss distance, touchdown speed and touchdown attitude exist only for episodes that reach the ground. Paired comparisons of these metrics use only episodes where **both** controllers touched down.
- The **number and proportion of excluded pairs** is reported per comparison, split by which controller failed to touch down.
- These results are **secondary**. Conditioning on touchdown is conditioning on an outcome that the controllers themselves affect, so the comparison can be affected by **selection bias**: e.g., a controller that touches down only in easier episodes can appear more accurate. This is discussed explicitly whenever such a metric is reported.
- **Primary outcomes are computed over all evaluation episodes:** success rate, failure-category distribution, terminal miss distance and terminal speed (defined at termination for every episode), tracking error, control effort and constraint violations.

#### 9.2.6 Non-inferiority margin (H5): justification required before use
- The earlier draft's 2-percentage-point margin is **withdrawn as a default**. No margin is used until it has been justified and frozen in `FROZEN_CONFIG.md` **before** the main experiments.
- The required justification has three parts:
  1. **Practical relevance:** a written rationale for the largest increase in episode-level violation rate that would still be considered acceptable *in this educational benchmark*. No real-world safety meaning is implied.
  2. **Measurability:** the margin must exceed what the planned evaluation can resolve. From the pilot's discordance rate between C2 and C4, a power calculation for the paired non-inferiority test determines the number of episodes (and seeds) needed for 80% power at one-sided α = 0.025. For example, with about 6% discordant pairs, 200 paired episodes give a 95% CI half-width of roughly ±3.4 percentage points. A 2-point margin would then be **unresolvable** without more episodes.
  3. **Precedent:** the margin-setting logic follows general non-inferiority guidance (ICH E9 [R22]), adapted to this simulation context. Its applicability is limited and stated as such.
- **If no defensible margin can be set,** H5 is **downgraded to descriptive**: the difference in violation rates is reported with its hierarchy-respecting 95% CI, and no non-inferiority claim is made.

#### 9.2.7 Multiplicity, significance and reporting
- **Multiplicity:** Holm–Bonferroni [R18] across the confirmatory family H1–H5 (H5 only if its margin was justified). Ablations, sensitivity analyses and per-seed episode-level tests are labeled exploratory or descriptive.
- **Significance level:** α = 0.05, two-sided except the one-sided H5 test. Effect sizes and CIs always accompany p-values.
- **Reporting:** every number states **n independent training seeds** and **n evaluation episodes** separately, the analysis level (L1/L2), and the test used. Null and negative findings appear in the main results.

### 9.3 Runtime and compute reporting
The results include a table with: hardware, OS, Python and package versions, training wall-clock time per seed, evaluation time, per-step controller cost, and total CPU-hours actually spent.

---

## 10. Technology Stack and Dependencies

All dependencies are free, open-source and run locally.

| Category | Package | Purpose |
|---|---|---|
| Language | Python ≥ 3.11 (tested 3.11, 3.12) | |
| Numerics | NumPy, SciPy | Arrays, RK4, `expm`, DARE, statistics |
| Environment | Gymnasium | Standard RL environment API |
| Optimization | CVXPY, Clarabel | MPC-inspired QP |
| RL | PyTorch (CPU wheel), Stable-Baselines3 | PPO for C3 and C4 |
| Data | Pandas, PyArrow | Results tables (CSV / Parquet) |
| Plots | Matplotlib | Publication figures |
| Dashboard | Streamlit | Local results dashboard |
| Config | PyYAML | Experiment configurations |
| Testing | pytest, pytest-cov, Hypothesis | Unit, coverage and property-based tests |
| Quality | Ruff | Linting and formatting |
| CI | GitHub Actions | Free for public repositories |

Version ranges are pinned in `pyproject.toml` and `requirements.txt` at M0 using then-current stable releases. PyTorch is installed from the official CPU index (`https://download.pytorch.org/whl/cpu`) to avoid large CUDA downloads.

---

## 11. Repository Structure

```
Aero-RLMPC/
├── .github/workflows/ci.yml
├── aero_rlmpc/
│   ├── __init__.py
│   ├── atmosphere/        density.py · wind.py · turbulence.py · gusts.py
│   ├── dynamics/          params.py · model.py · integrators.py · linearize.py
│   ├── envs/              descent_env.py · scenarios.py · sensors.py · wrappers.py
│   ├── controllers/       base.py · baseline.py · mpc.py · ppo.py · residual.py · (lqr.py, mpc_dob.py optional)
│   ├── training/          train.py · callbacks.py · checkpoints.py
│   ├── evaluation/        runner.py · metrics.py · statistics.py · sensitivity.py · manifest.py
│   ├── visualization/     plots.py · trajectories.py · animation.py
│   └── utils/             config.py · seeding.py · io.py · logging.py
├── configs/
│   ├── env/               default.yaml · splits.yaml
│   ├── controllers/       baseline.yaml · mpc.yaml · ppo.yaml · hybrid.yaml
│   └── experiments/       pilot.yaml · main.yaml · ablations.yaml · sensitivity.yaml
├── scripts/               benchmark_throughput.py · train.py · evaluate.py · run_experiment.py · make_figures.py · make_report.py
├── dashboard/             app.py
├── tests/                 unit/ · integration/ · regression/ · conftest.py
├── results/               summaries/ (committed) · benchmarks/ (committed) · raw/ (git-ignored)
├── figures/               (committed, regenerated from summaries)
├── docs/                  SPECIFICATION.md · METHODOLOGY.md · COMPUTE_BUDGET.md · FROZEN_CONFIG.md
│                          RESULTS.md · COMMIT_PROGRESS.md · references.bib · paper/
├── README.md · LICENSE (MIT) · pyproject.toml · requirements.txt · requirements-dev.txt · .gitignore
```

---

## 12. Testing Strategy and Continuous Integration

### 12.1 Test layers
| Layer | Tests |
|---|---|
| Physics | RK4 order ≈ 4 under step halving; free-fall analytic match; energy conserved with drag, thrust and damping off; no NaN/Inf |
| Atmosphere | Density positive and monotone without anomalies; anomaly layers bounded; parameter sampling stays in range |
| Disturbances | OU stationary variance ≈ σ² (statistical tolerance); gust starts and ends at 0 and peaks at A; shear monotone; identical seed ⇒ identical sequence |
| Linearization | Analytic Jacobians match central finite differences (rtol 1e-5) |
| MPC-inspired | Feasible from sampled states; action box respected; forced solver failure triggers the fallback; problem is DPP-compliant |
| Hybrid | Residual a = 0 ⇒ u = u_MPC exactly; ‖u − u_MPC‖ ≤ β always; output always inside the box |
| Environment | `gymnasium.utils.env_checker.check_env`; reset/step determinism; each termination condition reachable |
| Property-based (Hypothesis) | Random valid states and actions never crash or produce NaN; actions always clipped into bounds |
| Training | ~2k-step smoke runs of C3 and C4; checkpoint save → resume continues the step count |
| Statistics | Bootstrap, Wilson, McNemar and Wilcoxon checked against SciPy and hand-computed values |
| Sensitivity | Threshold re-scoring matches direct re-evaluation on a small sample |
| Regression | Fixed-seed C1 and C2 rollouts reproduce stored golden metrics within tolerance |

Tests are marked `slow` (training smoke tests) or `fast`. Coverage target: ≥ 85% of `aero_rlmpc/`, excluding scripts.

### 12.2 GitHub Actions (`.github/workflows/ci.yml`)
- **Triggers:** `push` and `pull_request`.
- **Matrix:** `ubuntu-latest` and `windows-latest` × Python 3.11 and 3.12 (author decision). Lightweight tests only.
- **Steps:**
  1. checkout
  2. set up Python with pip cache
  3. install CPU PyTorch and the dev requirements
  4. `ruff check .` and `ruff format --check .`
  5. import check: `python -c "import aero_rlmpc"`
  6. `pytest -m "not slow" --cov=aero_rlmpc --cov-report=xml --cov-report=term`
  7. upload the coverage report as a workflow artifact
- A separate weekly or manual job may run the `slow` smoke tests.
- CI **never** runs long RL training. No secrets or paid services are needed.

---

## 13. Dashboard and Reporting

**Streamlit dashboard** (`dashboard/app.py`). It runs locally with `streamlit run dashboard/app.py`, reads only committed summary CSVs and figures, and never trains anything. It will have these pages:
1. **Overview:** experiment configuration, seeds, steps actually completed, hardware.
2. **Controller comparison:** success rates with Wilson CIs per split.
3. **Touchdown errors:** distributions of pad miss distance, touchdown speed and attitude.
4. **Tracking and effort:** position/velocity errors and normalized control effort.
5. **Robustness:** ID vs. held-out degradation; sensitivity sweeps.
6. **Training:** reward and success learning curves (mean ± CI across seeds).
7. **Statistics:** hypothesis tests with effect sizes and Holm-adjusted p-values.
8. **Trajectory viewer:** replay an evaluation episode by seed, the same one for every controller.

**Fallback:** `scripts/make_report.py` produces a static HTML report from the same CSVs and figures, in case Streamlit adds too much complexity.

---

## 14. Deliverables, Milestones and Local Setup

### 14.1 Deliverables
1. Installable package `aero_rlmpc` with `pyproject.toml` and `requirements*.txt`
2. Gymnasium descent environment with configurable atmosphere, wind and uncertainty
3. Four main controllers (C1–C4); optional C5/C6 if time allows
4. Throughput benchmark, training (resumable), evaluation and experiment scripts
5. Automated tests and GitHub Actions CI with coverage
6. Benchmark result summaries (CSV) and figures
7. `docs/RESULTS.md` statistical report and `docs/COMPUTE_BUDGET.md`
8. Methodology document and research paper draft
9. Verified bibliography (`docs/references.bib`)
10. Streamlit dashboard (or static HTML report)
11. README with Windows PowerShell setup, MIT `LICENSE`, `.gitignore`
12. `docs/COMMIT_PROGRESS.md`

### 14.2 Development milestones
Commit counts are **planning estimates** toward the 300-commit target, not quotas.

| # | Milestone | Main outputs | Est. commits | Exit criterion |
|---|---|---|---|---|
| M0 | Foundation | Spec, README, MIT license, packaging, `.gitignore`, config/seed utils, CI workflow, commit tracker | 14 | CI green; package imports |
| M1 | Atmosphere | Density profile, anomaly layers, parameter sampling | 20 | Atmosphere tests pass |
| M2 | Dynamics | Model, RK4, analytic Jacobians, ZOH discretization | 20 | Convergence and Jacobian tests pass |
| M3 | Environment | Gymnasium env, sensors, termination, splits | 24 | `check_env` and determinism tests pass |
| M4 | Disturbances & uncertainty | Shear, OU turbulence, gusts, randomization, held-out splits | 20 | Statistical disturbance tests pass |
| M5 | Baseline (C1) | Cascaded PD/PID, tuning script, frozen gains | 12 | Lands reliably in calm-nominal |
| M6 | MPC-inspired (C2) | Linearized QP (CVXPY + Clarabel), DARE terminal cost, soft constraints, fallback, timing | 32 | Feasibility and constraint tests; timing measured |
| M7 | Standalone PPO (C3) | SB3 pipeline, callbacks, checkpoints, resume, throughput benchmark | 24 | Learns in calm; resume test passes |
| M8 | Hybrid (C4) | Residual wrapper, zero init, bounded residual, training | 24 | a = 0 equivalence and bound tests; learns |
| M9 | Evaluation & statistics | Paired runner, metrics, bootstrap/IQM, tests, sensitivity re-scoring | 28 | Statistics tests vs. references |
| M10 | Experiments | Throughput → budget decision → pilot → frozen config → main runs → ablations → sensitivity | 24 | All completed runs reported with actual steps and seeds |
| M11 | Visualization & dashboard | Figures, trajectory animations, Streamlit app, static report fallback | 24 | Dashboard runs locally from committed CSVs |
| M12 | Documentation & paper | Reference verification against original sources (gate before drafting), then methodology, results, paper draft, verified bibliography | 20 | All pending references verified or removed; complete draft |
| M13 | Hardening & release | Profiling, refactors, coverage, final integration, `v1.0.0` tag | 14 | All tests green; release tagged |
| | **Total** | | **300** | |

### 14.3 Local setup (Windows PowerShell)
Prerequisites: Python 3.11 or 3.12 from python.org, and Git for Windows 2.29 or newer. The repository uses **SHA-256** object IDs, which older Git versions cannot clone.

Check the Git version:
```powershell
git --version
```
Clone the repository and enter it:
```powershell
git clone https://github.com/Flotrpy/Aero-RLMPC.git
```
```powershell
Set-Location Aero-RLMPC
```
Verify the commit identity before any commit:
```powershell
git config user.name "Affan Shaik"
```
```powershell
git config user.email "100040591+Flotrpy@users.noreply.github.com"
```
```powershell
git config user.name; git config user.email; git remote -v; git branch --show-current
```
Create and activate a virtual environment. If activation is blocked, run the `Set-ExecutionPolicy` line once.
```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```
```powershell
py -3.11 -m venv .venv
```
```powershell
.\.venv\Scripts\Activate.ps1
```
Install dependencies (CPU-only PyTorch first). Available once M0 lands.
```powershell
python -m pip install --upgrade pip
```
```powershell
pip install torch --index-url https://download.pytorch.org/whl/cpu
```
```powershell
pip install -r requirements-dev.txt
```
```powershell
pip install -e .
```
Run the checks:
```powershell
ruff check .
```
```powershell
pytest -m "not slow"
```
Planned later commands (M7–M11):
```powershell
python scripts/benchmark_throughput.py --config configs/experiments/pilot.yaml
```
```powershell
python scripts/train.py --config configs/experiments/main.yaml --controller hybrid --seed 0
```
```powershell
python scripts/train.py --resume results/raw/hybrid_seed0
```
```powershell
streamlit run dashboard/app.py
```

---

## 15. Safety, Scope, Risks and Limitations

### 15.1 Safety and scope
- The simulation is educational and non-deployable: everything is normalized and synthetic, with no real vehicle specifications.
- No output of this project is flight-control guidance. Controllers and policies are not validated for, or intended for, any hardware.
- "Target landing pad" means a location on simulated ground only. The project includes no targeting, guidance-to-target against objects, or real airspace use.

### 15.2 Risk register
| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| MPC in the training loop makes C4 training too slow on CPU | Medium | High | Measure throughput first; DPP compile-once; parallel envs; documented fallback (500k steps / 5 seeds) |
| PPO fails to learn the task (standalone) | Medium | Medium | Reward-shaping pilot; curriculum on wind level if needed (documented); report failure honestly. A weak PPO baseline is a result, not a bug to hide |
| Hybrid gives no improvement | Medium | Low (scientifically) | Two-sided hypotheses; null results are reported in full |
| Tuning-effort imbalance favors one controller | Medium | Medium | Equal, documented tuning budgets; tuning limited to the pilot and training splits only |
| Solver infeasibility or numerical failures | Low–Med | Medium | Soft constraints, fallback chain, failure counts reported |
| Non-determinism across platforms | Medium | Low | Single-thread torch for determinism tests; tolerances; CI on Windows and Linux |
| Data leakage between training and test | Low | High | Disjoint seed ranges enforced in code and checked by tests |
| Long runs interrupted | Medium | Medium | Checkpoints every 50k steps; `--resume`; manifest status field |
| Scope creep (optional controllers, extra features) | Medium | Medium | Optional items gated behind M10 |

### 15.3 Limitations (stated in the paper)
- Toy 2D physics: constant mass, no aerodynamic moments, no propellant or engine dynamics, no 3D effects. Results do not transfer to real vehicles.
- The disturbance models are simplified, normalized approximations inspired by published model forms. They are not validated atmospheric data.
- The MPC-inspired controller is a single-QP linearized scheme, not state-of-the-art nonlinear MPC.
- The bounded residual has no formal stability or state-constraint guarantee.
- 5–10 training seeds limits statistical power for between-seed effects.
- The primary references come from robotics domains (manipulation and humanoid locomotion). They inspire the method but are not evidence for descent control.

---

## 16. GitHub Ownership, Contributor Identity and Commit Requirements

*Preserved as specified by the author.*

### 16.1 Official repository
https://github.com/Flotrpy/Aero-RLMPC. All development, source code, documentation, tests, research materials and releases belong to the GitHub account **Flotrpy**. Sole contributor: **Affan Shaik**.

### 16.2 Contributor restrictions
1. All project commits use the Git author name `Affan Shaik`.
2. Use the verified GitHub email associated with the Flotrpy account for commit attribution. **Verify the configured email before committing.**
3. No Claude, Anthropic, Claude Code, AI agents, bots or other identities as contributors or commit co-authors.
4. No `Co-authored-by` metadata for Claude or other AI tools.
5. No other contributors or collaborators added to the repository.
6. No Claude branding or attribution in repository credits, contributor lists, commit metadata or project documentation.
7. No commits under a different GitHub account.

All code changes are reviewed and approved by Affan Shaik before they are committed. Authorship is never fabricated, existing historical commits are never rewritten to misrepresent who created them, and existing contributors are never concealed. The repository history is inspected first, and any discrepancies are reported before work proceeds.

### 16.3 Git configuration
Verify before development: `git config user.name "Affan Shaik"`, `git config user.email`, `git remote -v`, `git branch --show-current`. The configured email must be verified on the Flotrpy account. The official remote is `https://github.com/Flotrpy/Aero-RLMPC.git`. The primary branch is `main`. Authentication tokens, passwords and credentials are never exposed.

### 16.4 300 meaningful commits
The project-wide target is **300 meaningful Git commits**, showing genuine incremental progress across: research architecture and initialization, simulation environment, synthetic atmospheric modeling, disturbance generation, baseline controller, MPC, PPO training pipeline, residual RL integration, hybrid controller, automated testing, benchmarking and statistics, data processing and visualization, research documentation, dashboard, and bug fixes, optimization, refactoring and final integration.

### 16.5 Commit quality rules
Commits use Conventional Commits (`feat:`, `fix:`, `test:`, `docs:`, `refactor:`, `perf:`, `ci:`, `chore:`). The following are never allowed: empty commits; artificial or spam commits; duplicate commits; repeated changes made only to raise the count; splitting trivial changes unnecessarily; deliberately broken code; fabricated history. Every commit has a meaningful description, relevant tests run before committing, and the repository stays clean. Code quality, research integrity and stability always take priority over the number.

### 16.6 Commit progress tracker
`docs/COMMIT_PROGRESS.md` records: total meaningful commits completed, commits per milestone, latest completed milestone, remaining work, and the date of the latest recorded milestone (EST).

### 16.7 GitHub synchronization
Work is regularly synchronized with `origin/main`. Before every push:
1. check the branch
2. check the working tree
3. review the staged changes
4. verify the commit identity
5. run the relevant tests
6. confirm the remote URL
7. push with the authenticated Flotrpy account

No force-push or overwriting of remote history without explicit authorization. A push is never reported as done unless GitHub confirms it.

### 16.8 Final GitHub requirements
| Requirement | Target |
|---|---|
| Repository | Flotrpy/Aero-RLMPC |
| Sole contributor | Affan Shaik |
| Other contributors | None |
| Claude attribution | None |
| Total meaningful commits | 300 |
| Primary branch | main |
| Project budget | $0 |
| Remote synchronization | GitHub |

### 16.9 Verified state (2026-12-02, EST)
| Item | Status |
|---|---|
| Pre-existing history | None; the remote was empty, so there were no discrepancies |
| Commits so far | 1: `docs: add draft technical specification (sections 1-16)`, authored by Affan Shaik, linked to Flotrpy on GitHub |
| `user.name` / `user.email` | `Affan Shaik` / `100040591+Flotrpy@users.noreply.github.com` (Flotrpy no-reply address, chosen by the author) |
| Object format | SHA-256 (matches the GitHub repository) |
| Co-author trailers | None |

*Note for the author:* many science fairs, competitions and journals require disclosing AI-tool assistance in their own forms or methods sections, independent of repository attribution. Check the target venue's rules.

---

## Part II — Planning Summary

### A. Final architecture
- Layered modules: atmosphere → dynamics → environment → controllers → training → evaluation → statistics → visualization/dashboard (§3).
- All controllers implement `reset(seed)` and `act(obs) → (u_normalized, info)`.
- C4 composes C2: `ResidualController(base=MPCController, policy=SB3 PPO, beta)`, with u = clip(u_MPC + β ⊙ a).
- During C4 training, a Gymnasium wrapper (`ResidualActionWrapper`) runs the MPC inside the env step. PPO's action is therefore the residual a, and the observation is augmented with u_MPC and the MPC prediction.
- The plant uses true randomized parameters. The MPC uses nominal parameters and assumes zero wind.
- All randomness comes from one `SeedSequence` per episode, with independent child streams for initial state, parameters, turbulence, gusts and sensor noise. This enables identical test conditions across controllers.

### B. Final directory structure
See §11.

### C. Dependency list
**Runtime:** numpy, scipy, gymnasium, cvxpy, clarabel, torch (CPU), stable-baselines3, pandas, pyarrow, matplotlib, pyyaml, streamlit.
**Development:** pytest, pytest-cov, hypothesis, ruff.
All are free and run locally. Exact versions are pinned at M0 (§10).

### D. Experiment design
- 4 controllers × 6 splits (calm, ID-test, 3 held-out, plus validation for learning curves) × 200 paired episodes.
- 10 training seeds × 1M steps for C3 and C4 (fallback: 5 seeds or 500k steps), decided from measured throughput and a pilot.
- Prioritized ablations (β, residual observations, initialization, horizon, lag) and sensitivity analysis (thresholds re-scored; T_max, k_D, ρ_s sweeps).
- Statistics: hierarchy-aware analysis (independent training seeds vs. evaluation episodes); McNemar exact for paired binary outcomes; Wilcoxon with documented assumptions and Pratt zero handling, or permutation tests; seed-level and two-stage bootstrap CIs; Holm correction; non-inferiority only with a justified margin (§9.2).

### E. Testing strategy
Unit, property-based, integration, regression and statistics tests (§12.1). CI on push and PR runs Ruff, import checks, fast deterministic tests and coverage on Windows and Linux, with no long training (§12.2).

### F. Development milestones
M0–M13, an estimated 300 meaningful commits, with exit criteria (§14.2).

### G. Risks and limitations
See §15.2 (risk register) and §15.3 (limitations).

### H. Research-paper outline

**Writing rules for the manuscript**
- No result, figure or number appears until it has been produced by a completed, logged run. Placeholders read `[pending: <experiment id>]`.
- Novelty is claimed only for the contributions in §2.4. Established methods are always attributed.
- **Robotics-domain evidence vs. this study.** Findings from the residual-learning and MPC/RL-blending literature (robot manipulation, humanoid locomotion) are cited as *methodological motivation* only. They are never presented as evidence about atmospheric descent. Every claim about descent comes from this project's own normalized, educational simulation and is limited to it.
- **Two levels of n are always reported separately.**
  - *Independent training seeds*: the number of separately trained C3/C4 models. This is the unit for learning-algorithm variability.
  - *Evaluation episodes*: the number of matched test episodes per split. This is the unit for per-condition outcome variability.
  - Evaluation episodes are never counted as if they were independent training replicates.
- **Paired analysis.** All controllers are evaluated on the same matched test conditions (§8.2), so controller comparisons use paired tests on matched episodes. Per-seed aggregates are used for between-seed comparisons of learned controllers.
- Citations use only entries from the consolidated reference list (§I). Any entry still marked *pending verification* must be verified before it is cited in the manuscript.

**1. Abstract**
- The research question (§2.1), verbatim or near-verbatim.
- One sentence on the setting: an educational, normalized 2D descent simulation of a reusable-rocket-style vehicle with synthetic atmospheric uncertainty, explicitly non-operational.
- The four controllers compared (C1–C4).
- Evaluation design: matched test conditions, held-out splits, number of independent training seeds and evaluation episodes stated separately.
- Main findings with effect sizes and 95% CIs `[pending]`, including null or negative results if those are what is observed.
- A one-sentence limitation: toy physics, no transfer claims.

**2. Introduction**
- Motivation: model-based controllers suffer under model mismatch, while model-free RL is sample-hungry and lacks explicit constraint handling. Residual learning is one proposed compromise.
- Prior residual and MPC/RL-blending results come from robotics. Whether similar behavior appears in a synthetic atmospheric-descent setting is untested *in this educational context*.
- The research question and the definitions of robustness and consistency (§2.1).
- Contributions, limited to §2.4: testbed, controlled matched comparison, held-out generalization protocol, ablations, sensitivity analysis, pre-registered statistics plan.
- Scope statement: educational, non-deployable, normalized units.

**3. Related Work**
- **3.1 Model predictive control.** Receding-horizon optimal control, linearization, soft constraints [R1]. The convex-optimization tooling used [R11, R12] is cited as software, not as a contribution.
- **3.2 Deep RL and PPO.** Policy-gradient RL and PPO's clipped objective [R2]. The implementation used [R13].
- **3.3 Residual policy learning.** Learning a correction on top of a base controller, with zero-initialized residuals [R3]. Residual RL for robot control [R4]. *Domain: robotic manipulation (simulation in [R3]).*
- **3.4 MPC/RL blending.** Output-level blending of MPC and a scaled RL policy, compared against standalone MPC and end-to-end RL [R5]. *Domain: humanoid locomotion with GPU-parallelized MPC; a preprint at the time of writing.* This work adopts the blending idea on the CPU, in a different and much simpler domain. Only claims confirmed verbatim from [R5] will be cited.
- **3.5 Domain randomization and robustness.** Training under randomized dynamics and visuals to improve robustness to variation [R6, R7]. The difference between randomization *within* the training range and evaluation on held-out ranges is explained.
- **3.6 Statistical evaluation in RL.** Seed variability and reporting practice [R8]. IQM, stratified bootstrap CIs and probability of improvement [R9]. Classical paired, interval, bootstrap and margin-setting methods used here [R15–R22].

**4. Simulation Environment**
- Normalized units and the 2D rigid-body model (§4–§5.1).
- Synthetic atmosphere: normalized exponential density with anomaly layers. Abstract wind: power-law shear, Dryden-inspired first-order turbulence [R10, model form only], 1−cosine gusts.
- Uncertainty: parametric randomization, sensor noise, optional actuator lag.
- Provisional parameters with rationale (§4.4), stated as **not** validated physical limits.
- Episode definition, success and failure criteria, train / validation / test / held-out splits.

**5. Controllers**
- C1 simple baseline; C2 MPC-inspired controller (single convex QP per step on a linearized nominal model, CVXPY + Clarabel); C3 standalone PPO; C4 hybrid u = clip(u_MPC + β ⊙ a).
- Shared reward, observation design, residual bound and zero initialization.
- Tuning budgets per controller, reported to address the risk of tuning imbalance.
- Optional C5/C6 only if completed, clearly labeled as secondary.

**6. Experimental Methodology**
- **Design:** controllers × splits × matched evaluation episodes (§8.1–8.3).
- **Independent training seeds** (C3, C4): count, seed values, steps per seed *as actually completed*, and the target-vs-fallback decision with its throughput justification (§7).
- **Evaluation episodes:** count per split and seed ranges, kept disjoint from training and validation.
- **Matched test conditions:** common random numbers per evaluation seed (§8.2).
- **Pilot and frozen configuration** (§8.5).
- **Statistical analysis plan** (§9.2):
  - *Units of analysis:* independent training seeds (L1) vs. evaluation episodes (L2), stated for every result (§9.2.1).
  - *Primary vs. secondary outcomes:* success, failure categories and other all-episode outcomes are primary. Touchdown-conditional metrics are secondary, with excluded-pair counts and a selection-bias discussion.
  - *Paired binary outcomes:* McNemar's exact test (C1 vs. C2 at the episode level; per-seed for learned controllers, descriptive).
  - *Paired continuous outcomes:* the primary procedure follows the pre-specified estimand (mean difference → paired bootstrap CI and sign-flip permutation test; location shift → Wilcoxon with Hodges–Lehmann; median → sign test). Assumptions, zero and tie handling (Pratt; sensitivity with wilcox/zsplit) and the proportion of zero differences are reported. There is no data-driven switching between procedures.
  - *Learned controllers:* seed-level bootstrap CIs (primary) and a two-stage seed→episode bootstrap (hierarchical sensitivity analysis; not claimed to be conservative). Learned vs. non-learned uses per-seed paired differences analyzed across seeds. Learned vs. learned treats seed groups as independent.
  - *Consistency:* bootstrap CIs on SD and IQR differences at the appropriate level.
  - *Constraint adherence:* non-inferiority only with a margin justified before the main runs (§9.2.6); otherwise descriptive.
  - *Multiplicity:* Holm–Bonferroni over the confirmatory family. Ablations and sensitivity analyses are labeled exploratory.
- **Ablations and sensitivity analysis** (§8.4, §8.6), with their reduced budgets reported.
- **Compute reporting** (§9.3).

**7. Results** *(all values `[pending]` until produced)*
- 7.1 Main comparison on ID-test: **primary, all episodes:** success rate (Wilson CI), failure-category distribution, terminal miss distance and terminal speed. **Secondary, conditional on touchdown:** touchdown errors (mean ± SD, median, IQR), with excluded-pair counts and a selection-bias note.
- 7.2 Robustness: ID → held-out degradation per controller.
- 7.3 Consistency: SD and IQR comparisons.
- 7.4 Constraint adherence and failure-mode breakdown.
- 7.5 Sample efficiency: learning curves (mean ± CI across independent training seeds), steps-to-threshold.
- 7.6 Compute cost: per-step controller time, training wall-clock time, total CPU-hours.
- 7.7 Ablations (exploratory).
- 7.8 Sensitivity to provisional parameters (exploratory).
- Every table and figure caption states **n training seeds** and **n evaluation episodes** separately, the test used, and whether comparisons are paired.

**8. Discussion**
- What the evidence does and does not show for the research question, including null or negative results.
- Where residual corrections helped or hurt (by split and by failure mode), and how much residual authority was actually used.
- Relation to robotics-domain findings [R3–R5]: agreement or disagreement is discussed as *consistency with prior methodological observations*, not as cross-domain confirmation.
- Practical trade-offs: compute cost of the MPC in the loop vs. any performance change.

**9. Limitations and Threats to Validity**
- *Construct validity:* the toy physics and synthetic disturbances are not validated atmospheric or vehicle models (§15.3).
- *Internal validity:* tuning-effort imbalance, reward-shaping choices, pilot-phase threshold selection.
- *Statistical validity:* limited number of independent training seeds; exploratory status of ablations; multiplicity.
- *External validity:* no transfer to real systems; primary references come from robotics domains.
- The bounded residual has no formal stability or state-constraint guarantee.

**10. Conclusion and Future Work**
- An answer to the research question limited to the evidence obtained.
- Future work: optional C5/C6, richer (still educational) disturbance models, constrained or safe RL variants, more independent seeds if compute allows.

**11. Reproducibility Statement**
- Repository URL and release tag, commit SHA of the evaluated code.
- Exact configs and `FROZEN_CONFIG.md`. Training seeds and evaluation seed ranges.
- Hardware, OS, package versions, CPU-hours actually used.
- Exact commands (PowerShell) to reproduce each table and figure from committed summaries, and to re-run training.
- Statement of which runs, if any, were incomplete or used the fallback budget.

**12. References**
- Drawn only from §I. Unverified entries are verified, or else removed, before submission.

### I. Consolidated reference list

This is the single reference list for the project and supersedes the earlier separate list. Duplicates have been merged. In-text citations elsewhere in this spec (author–year) map to these IDs.

**Verification status**
- **Verified (arXiv record):** title, authors, year and identifier checked against the arXiv abstract page on 2026-12-02.
- **Pending verification:** details are from general knowledge and **must be checked against the publisher or official paper record** (proceedings, journal or DOI page) before the manuscript is drafted (M12). Entries that cannot be verified are removed.

| ID | Reference | Used for | Status |
|---|---|---|---|
| R1 | Rawlings, J. B., Mayne, D. Q., & Diehl, M. M. (2017). *Model Predictive Control: Theory, Computation, and Design* (2nd ed.). Nob Hill Publishing. | MPC background (paper §3.1) | Pending verification |
| R2 | Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). Proximal Policy Optimization Algorithms. arXiv:1707.06347. | PPO (paper §3.2) | Pending verification |
| R3 | Silver, T., Allen, K., Tenenbaum, J., & Kaelbling, L. (2018). Residual Policy Learning. arXiv:1812.06298. https://arxiv.org/abs/1812.06298 | Residual learning method (paper §3.3). *Robotics domain: simulated manipulation (MuJoCo).* | **Verified (arXiv record)** |
| R4 | Johannink, T., et al. (2019). Residual Reinforcement Learning for Robot Control. *IEEE International Conference on Robotics and Automation (ICRA)*. | Residual RL (paper §3.3). *Robotics domain.* Full author list to be confirmed. | Pending verification |
| R5 | Jeon, S. H., Lee, H. J., Hong, S., & Kim, S. (2025). Residual MPC: Blending Reinforcement Learning with GPU-Parallelized Model Predictive Control. arXiv:2510.12717 (preprint). https://arxiv.org/abs/2510.12717 | MPC/RL output blending (paper §3.4). *Robotics domain: humanoid locomotion.* | **Verified (arXiv record)**. Implementation details beyond the abstract (e.g., specific λ value, solver settings) are not yet verified verbatim and will not be cited until checked. |
| R6 | Tobin, J., Fong, R., Ray, A., Schneider, J., Zaremba, W., & Abbeel, P. (2017). Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World. *IEEE/RSJ IROS*. | Domain randomization (paper §3.5) | Pending verification |
| R7 | Peng, X. B., Andrychowicz, M., Zaremba, W., & Abbeel, P. (2018). Sim-to-Real Transfer of Robotic Control with Dynamics Randomization. *IEEE ICRA*. | Dynamics randomization (paper §3.5) | Pending verification |
| R8 | Henderson, P., Islam, R., Bachman, P., Pineau, J., Precup, D., & Meger, D. (2018). Deep Reinforcement Learning that Matters. *AAAI Conference on Artificial Intelligence*. | Seed variability and reporting (paper §3.6) | Pending verification |
| R9 | Agarwal, R., Schwarzer, M., Castro, P. S., Courville, A., & Bellemare, M. G. (2021). Deep Reinforcement Learning at the Edge of the Statistical Precipice. *Advances in Neural Information Processing Systems (NeurIPS)*. | IQM, stratified bootstrap, probability of improvement (paper §3.6) | Pending verification |
| R10 | U.S. Department of Defense (1980). MIL-F-8785C, *Military Specification: Flying Qualities of Piloted Airplanes*. | Mathematical form of a Dryden-type turbulence filter **only** (paper §4). **Not** cited as validation of the synthetic atmosphere, its parameters, or any vehicle model. | Pending verification |
| R11 | Diamond, S., & Boyd, S. (2016). CVXPY: A Python-Embedded Modeling Language for Convex Optimization. *Journal of Machine Learning Research*, 17(83). | Software: QP modeling | Pending verification |
| R12 | Goulart, P. J., & Chen, Y. (2024). Clarabel: An Interior-Point Solver for Conic Programs with Quadratic Objectives. arXiv:2405.12762. | Software: QP solver | Pending verification |
| R13 | Raffin, A., Hill, A., Gleave, A., Kanervisto, A., Ernestus, M., & Dormann, N. (2021). Stable-Baselines3: Reliable Reinforcement Learning Implementations. *Journal of Machine Learning Research*, 22(268). | Software: PPO implementation | Pending verification |
| R14 | Towers, M., et al. (2024). Gymnasium: A Standard Interface for Reinforcement Learning Environments. arXiv:2407.17032. | Software: environment API | Pending verification |
| R15 | McNemar, Q. (1947). Note on the sampling error of the difference between correlated proportions or percentages. *Psychometrika*, 12(2), 153–157. | Paired success comparison | Pending verification |
| R16 | Wilcoxon, F. (1945). Individual comparisons by ranking methods. *Biometrics Bulletin*, 1(6), 80–83. | Paired continuous comparison | Pending verification |
| R17 | Wilson, E. B. (1927). Probable inference, the law of succession, and statistical inference. *Journal of the American Statistical Association*, 22(158), 209–212. | Success-rate CIs | Pending verification |
| R18 | Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, 6(2), 65–70. | Multiplicity correction | Pending verification |
| R19 | Efron, B., & Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*. Chapman & Hall/CRC. | Bootstrap CIs | Pending verification |
| R20 | Pratt, J. W. (1959). Remarks on zeros and ties in the Wilcoxon signed rank procedures. *Journal of the American Statistical Association*, 54(287), 655–667. | Zero-difference handling in Wilcoxon tests | Pending verification |
| R21 | Davison, A. C., & Hinkley, D. V. (1997). *Bootstrap Methods and their Application*. Cambridge University Press. | Multi-stage (hierarchical) bootstrap | Pending verification |
| R22 | International Council for Harmonisation (1998). *ICH E9: Statistical Principles for Clinical Trials*. | General non-inferiority margin logic (adapted; limited applicability) | Pending verification |

**Consolidation notes**
- The earlier separate "References" list (Draft v0.1/v0.2) has been merged into this table. No duplicates remain.
- Software references for NumPy, SciPy, PyTorch, Pandas, Matplotlib and Streamlit will be added in M12 from each project's official "how to cite" page and marked verified only after being checked there.
- No reference in this list is cited as evidence about atmospheric descent. R3–R5 are robotics-domain methodological sources. R10 supports only a mathematical model form.
- R20–R22 were added in Draft v0.3 to support the refined statistical methodology. They are pending verification like R1, R2, R4 and R6–R19.
- **Verification gate:** R3 and R5 remain the only verified entries. Every other entry must be checked against its original publisher or official record before the manuscript is drafted (M12 exit criterion). Unverifiable entries are removed, not cited.

### J. Author decisions log

| Date (EST) | Decision |
|---|---|
| 2026-12-02 | **Hybrid:** the residual PPO corrects the **normalized MPC-inspired controller output** (§6.1, C4.1). |
| 2026-12-02 | **Commit approval:** milestone-level. The author reviews the diffs and test results for a milestone. After approval, that milestone may be committed as multiple meaningful commits. Nothing is committed or pushed before approval. |
| 2026-12-02 | **Optional controllers (C5, C6):** started only after C1–C4 are complete or their main experiments are safely underway (§6.2). |
| 2026-12-02 | **CI:** Windows and Linux × Python 3.11 and 3.12; lightweight tests only, no long training (§12.2). |
| 2026-12-02 | **Paper outline and consolidated references:** approved in principle, subject to the v0.3 corrections (statistics, hybrid definition, reference verification, MIL-F-8785C scope). |
| 2026-12-02 | **Non-inferiority:** the default 2-percentage-point margin is withdrawn. A margin is used only if justified before the main runs (§9.2.6). |
| 2026-12-02 | **Seeds:** target 10 independent training seeds. 5 seeds is a reduced-budget fallback with limited inferential power (§9.2.3). |
| 2026-12-02 | **Residual initialization:** zero-initialized policy-mean output and σ₀ = 0.1, both provisional pilot settings (§6.1, C4.5). **β** is selected on validation data only (C4.6). |
| 2026-12-02 | **References:** R3 and R5 verified; all others pending verification until checked against original sources. |
| 2026-12-02 | **Final statistical corrections (v1.0):** (1) touchdown-conditional metrics are secondary, with excluded pairs and selection bias reported, and all-episode outcomes are primary. To keep H2/H4 consistent with this, all-episode *terminal miss distance* and *terminal speed* were added as primary metrics (§9.1). (2) The two-stage bootstrap is described as a hierarchical sensitivity analysis with no conservativeness claim. (3) No automatic switch to permutation tests based on the zero proportion: the primary procedure follows the pre-specified estimand, and zero and tie handling plus sensitivity analyses are documented. |
| 2026-12-02 | **Specification v1.0 approved and frozen.** Development begins with M0. |
| 2026-12-02 | **Contradiction fix (M0):** calm-nominal evaluation seeds moved from 0–49 to 500000–500049. They overlapped training seeds 0–9, violating the disjoint-seed rule (§8.1, §15.2). |
| 2026-12-02 | **Workflow:** the author authorized autonomous progress. Each milestone is reviewed, tested, committed and pushed without per-milestone approval. All §16 rules still apply (sole author Affan Shaik, no AI attribution, tests before every commit, no force-push, no history rewriting). |
| 2026-12-02 | **Contradiction fix (M6):** the §5.5 soft constraint z_i ≥ −ε_z,i made touchdown unreachable: the optimizer hovered just above the pad and landed 0 of 50 validation episodes. The constraint is now z_i ≥ z_floor − ε_z,i with a configurable `constraints.altitude_floor` ≤ 0 (frozen at −0.05). Setting the floor to 0 recovers the original form. The comparison is recorded in `results/summaries/mpc_tuning.csv`. |
| 2026-12-03 | **Reference verification (M12):** R1–R9 and R11–R22 verified against original or authoritative sources; R19's year corrected to 1994. R10 (MIL-F-8785C) removed: its date and Dryden-form content could not be confirmed. Implementation details that differ from this text (random-sign offsets, split counts, bibliography location) are documented in the paper's Appendix C. Audit: `docs/REFERENCES.md`. |
