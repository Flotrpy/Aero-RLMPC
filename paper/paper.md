---
title: "Hybrid Model-Predictive and Residual Reinforcement-Learning Control for a Simplified 2D Atmospheric Descent of a Reusable-Rocket-Style Vehicle"
author: "Affan Shaik"
date: "Draft v0.1, 2026-12-03. Experiments not yet run: every result below is a placeholder."
bibliography: references.bib
---

> **Status of this draft.** The methods in sections 4 to 6 describe the code in this repository at the commit that contains this file. **No experiment has been run.** Every results value is the literal marker `[pending]`; the appendix A states which analysis fills each slot. Nothing in this draft is a finding. The few numbers that are quoted (appendix B) are sanity-tuning and benchmark figures already committed to the repository and are labelled as such.
>
> **Educational and non-operational.** This is an educational, non-deployable simulation study in normalized, dimensionless units with a synthetic atmosphere. No parameter, threshold, controller gain or trained policy represents a real vehicle, and none may be used as flight-control guidance. The study concerns control methodology, not the engineering of launch or landing systems.

# 1. Abstract

*Can combining a model-based predictive controller with a residual reinforcement-learning policy improve robustness and consistency in a simulated descent environment under uncertain atmospheric conditions?* We study this question in an educational, normalized 2D descent simulation of a reusable-rocket-style vehicle with synthetic atmospheric uncertainty (altitude-dependent density, wind shear, turbulence and gusts, parameter uncertainty and sensor noise). The simulation is explicitly non-operational. Four controllers are compared: a cascaded PD/PID baseline (C1), an MPC-inspired controller that solves one convex quadratic program per step on a linearized nominal model (C2), a standalone Proximal Policy Optimization policy (C3), and a hybrid (C4) that adds a bounded, zero-initialized residual PPO correction to the output of C2. All controllers are evaluated on matched test conditions (common random numbers) over an in-distribution split and held-out wind, atmosphere and combined splits. The planned design uses 10 independent training seeds per learned controller and 200 evaluation episodes per split; the numbers actually completed are `[pending: main]`, and independent training seeds and evaluation episodes are always reported separately. Main findings with effect sizes and 95% confidence intervals: `[pending: main, hypothesis_tests]`, including null or negative results if those are what is observed. All conclusions are limited to a toy model with simplified physics, and no claim of transfer to real vehicles is made.

# 2. Introduction

Model-based controllers such as model predictive control (MPC) handle constraints explicitly and are interpretable, but their performance depends on how well their internal model matches the plant [@rawlings2017mpc]. Model-free reinforcement learning (RL), for example Proximal Policy Optimization (PPO) [@schulman2017ppo], can learn to compensate for effects the designer did not model, but it needs many samples, offers no explicit constraint handling and may generalize poorly outside its training conditions. Residual learning is one proposed compromise: a learned correction is added to the output of an existing controller [@silver2018residual; @johannink2019residual]. Output-level blending of an MPC with a scaled RL policy has also been studied [@jeon2025residualmpc].

The prior residual and MPC/RL-blending results cited here come from robotics: manipulation in simulation and on a real assembly task [@silver2018residual; @johannink2019residual] and locomotion of a humanoid robot with GPU-parallelized MPC [@jeon2025residualmpc]. They are methodological motivation only. None of them is evidence about atmospheric descent, and whether similar behavior appears in a synthetic descent setting is untested *in this educational context*.

**Research question.** "Can combining a model-based predictive controller with a residual reinforcement-learning policy improve robustness and consistency in a simulated descent environment under uncertain atmospheric conditions?" The two key words are defined so that they can be measured.

- *Robustness*: how well performance holds up from in-distribution (ID) test conditions to held-out (OOD) atmospheric and disturbance conditions, measured by success rate, touchdown errors and the ID-to-OOD drop.
- *Consistency*: how much outcomes vary, measured by the across-episode standard deviation and interquartile range of terminal errors and by the across-training-seed variability of learned controllers.

**Hypotheses** (pre-specified; H1 to H4 are tested two-sided so that the experiment can show the hybrid better, worse or equivalent; H5 is a one-sided non-inferiority test).

| ID | Hypothesis (alternative) | Primary metric |
|---|---|---|
| H1 | Hybrid and MPC-inspired success rates differ | Success rate (ID-test, OOD-wind) |
| H2 | Hybrid and PPO differ in ID-to-OOD degradation | Drop in success rate (all episodes); secondary: drop in touchdown error (conditional on touchdown) |
| H3 | Hybrid and PPO differ in environment steps needed to reach the success threshold | Steps to threshold; learning-curve area under the curve |
| H4 | Hybrid and MPC-inspired differ in outcome consistency | SD and IQR of terminal miss distance and terminal speed (all episodes) |
| H5 | Hybrid's episode-level constraint-violation rate is not worse than MPC-inspired's by more than a margin $\delta_{NI}$ | Violation rate (non-inferiority; descriptive only if no margin was justified before the main runs) |

**Contributions** (limited to what is proposed here; established methods are attributed to their sources).

1. An open, CPU-only, reproducible educational testbed for hybrid MPC and residual-RL control in a synthetic 2D descent setting.
2. A controlled four-way comparison (baseline, MPC-inspired, PPO, hybrid) on identical, seeded test conditions.
3. An ID versus held-out generalization protocol over synthetic wind, density and parameter shifts.
4. Ablations of residual authority, MPC horizon, residual observations and initialization.
5. A sensitivity analysis of the provisional physics and landing thresholds.
6. A pre-specified statistics plan applied to the comparison.

No novelty is claimed for MPC, PPO, residual learning, MPC/RL blending, domain randomization or the statistical methods; they are cited in section 3.

**Scope.** Everything is normalized and synthetic. "Target landing pad" means a location on simulated ground only.

# 3. Related work

**3.1 Model predictive control.** Receding-horizon optimal control, linearization and soft constraints are standard material [@rawlings2017mpc]. The convex-optimization tooling used here is cited as software, not as a contribution: CVXPY for modelling [@diamond2016cvxpy; @agrawal2018rewriting] and Clarabel as the solver [@goulart2024clarabel].

**3.2 Deep RL and PPO.** PPO alternates between collecting data and optimizing a clipped surrogate objective over several epochs of minibatch updates [@schulman2017ppo]. We use the Stable-Baselines3 implementation [@raffin2021sb3].

**3.3 Residual policy learning.** Residual Policy Learning improves an initial controller by learning a residual on top of it with model-free deep RL; the initial controllers studied include hand-designed policies and model-predictive controllers, the tasks are six simulated MuJoCo manipulation tasks, and the residual is initialized so that it is zero by zeroing the last layer of its network [@silver2018residual]. Residual RL has also been used for robot control by decomposing a problem into a part solved by conventional feedback control and a residual solved with RL, the final policy being their superposition, demonstrated on a real-world block-assembly task [@johannink2019residual]. *Domain: robotic manipulation.*

**3.4 MPC and RL blending.** A GPU-parallelized residual architecture blends MPC and RL outputs at the torque level, with the policy output multiplied by a scalar factor, and compares the result with standalone MPC and end-to-end RL [@jeon2025residualmpc]. *Domain: locomotion of a humanoid robot, simulation and hardware; a preprint at the time of writing.* The present work adopts the output-level blending idea on the CPU in a different and much simpler domain; it uses its own formulation (section 5.4) and does not reuse any value from that work.

**3.5 Domain randomization and robustness.** Randomizing the rendering of simulated images has been used to transfer an object detector from simulation to the real world [@tobin2017domain], and randomizing simulator dynamics during training has been used to obtain policies that adapt to different dynamics on a pushing task with a robot arm [@peng2018dynamics]. Our training conditions randomize parameters *within* a training range; the held-out splits evaluate *outside* that range, which tests extrapolation rather than interpolation.

**3.6 Statistical evaluation in RL.** Variability across seeds and non-determinism make reported RL results hard to interpret without significance metrics and standardized reporting [@henderson2018matters]. For few-run regimes, interval estimates, performance profiles and the interquartile mean are advocated, and the full text describes stratified bootstrap confidence intervals and the probability of improvement [@agarwal2021precipice]. Classical procedures used here: Wilson intervals for proportions [@wilson1927probable], McNemar's test for paired binary outcomes [@mcnemar1947note], the Wilcoxon signed-rank test [@wilcoxon1945individual] with Pratt's handling of zero differences [@pratt1959remarks], the bootstrap [@efron1994bootstrap; @davison1997bootstrap], the Holm step-down correction [@holm1979simple], and Tango's score statistic for paired non-inferiority [@tango1998equivalence]. The logic of specifying and justifying a non-inferiority margin follows general clinical-trial guidance [@ich1998e9], adapted to this simulation context; its applicability is limited and is stated as such in section 6.6.

# 4. Simulation environment

All quantities are dimensionless: characteristic length $L = 1$, normalized gravity $g = 1$ and mass $m = 1$, characteristic speed $\sqrt{gL} = 1$ and time $\sqrt{L/g} = 1$. The control period is $\Delta t = 0.05$ and the plant is integrated with four RK4 sub-steps per period under a zero-order-hold action.

## 4.1 State, actions and observations

The state is $s = [x, z, v_x, v_z, \theta, \omega]^\top$: horizontal offset from the pad centre, altitude above the pad, velocities, tilt from vertical and angular rate. The normalized action is $u = [u_T, u_\tau]^\top$ with throttle $u_T \in [0, 1]$ and abstract attitude command $u_\tau \in [-1, 1]$, mapped to thrust $T = T_{max} u_T$ and torque $\tau = \tau_{max} u_\tau$. Commands are clipped into this box. An optional first-order actuator lag with time constant $\tau_a$ is an ablation and is off by default.

The observation is $o = [s + \eta, \; t_{go}]$ with $\eta \sim \mathcal{N}(0, \mathrm{diag}(\sigma_{obs}^2))$, $\sigma_{obs}$ equal to 1% of a nominal scale of 1 for every state, and normalized time-to-go $t_{go} = \mathrm{clip}((t_{max} - t)/t_{max}, 0, 1)$ (seven numbers). Wind and the true parameters are not observed.

## 4.2 Dynamics

With relative air velocity $\mathbf{v}_{rel} = \mathbf{v} - \mathbf{w}(z, t)$ and quadratic drag with a lumped coefficient,

$$\mathbf{a}_D = -k_D \, \rho(z) \, \lVert \mathbf{v}_{rel} \rVert \, \mathbf{v}_{rel},$$

the equations of motion are

$$\dot x = v_x, \quad \dot z = v_z, \quad \dot v_x = \tfrac{T}{m}\sin\theta + a_{D,x}, \quad \dot v_z = \tfrac{T}{m}\cos\theta - g + a_{D,z}, \quad \dot\theta = \omega, \quad \dot\omega = \tfrac{\tau}{I} - c_\omega \omega.$$

Mass is constant. The normalized density combines an exponential profile with synthetic Gaussian anomaly layers,

$$\rho(z) = \max\!\Big(\rho_s e^{-z/H}\big(1 + \textstyle\sum_j a_j e^{-(z - z_j)^2 / (2\sigma_j^2)}\big), \; \rho_{min}\Big), \qquad \rho_{min} = 10^{-3}.$$

The wind is evaluated at the altitude of each integration stage; the turbulence and gust components are held constant over one control period.

## 4.3 Synthetic wind

$\mathbf{w}(z, t) = \big(w_{shear}(z) + w_{turb,x}(t) + w_{gust}(t), \; w_{turb,z}(t)\big)$, so shear and gusts act on the horizontal component only.

- *Power-law shear:* $w_{shear}(z) = \bar W \,(\max(z, z_{min})/z_{ref})^{\alpha}$ with $\alpha \sim U[0.1, 0.3]$, $z_{ref} = 1$ and $z_{min} = 0.05$.
- *First-order turbulence:* a per-axis Ornstein-Uhlenbeck filter $w[k+1] = e^{-\Delta t/\tau_c} w[k] + \sigma_w \sqrt{1 - e^{-2\Delta t/\tau_c}}\,\xi_k$, $\xi_k \sim \mathcal{N}(0, 1)$, $\tau_c = 1$, vertical standard deviation $0.5\,\sigma_w$, started from its stationary distribution. This is a simplified shaping filter named after the Dryden form; **no turbulence standard is cited, and neither this filter nor its parameters are claimed to represent real atmospheric turbulence.**
- *1-cosine gust:* $w_g(t) = \tfrac{A}{2}\big(1 - \cos(\pi (t - t_g)/d_g)\big)$ for $t \in [t_g, t_g + 2 d_g]$, with onset $t_g \sim U[1, 12]$ and half-duration $d_g \sim U[0.5, 1.5]$; the amplitude $A$ is drawn with a random sign.

| Wind level | $\lvert\bar W\rvert$ | $\sigma_w$ | $\lvert A\rvert$ | Used in |
|---|---|---|---|---|
| calm | 0 | 0 | 0 | Sanity check |
| light | $U[0, 0.1]$ | 0.02 | 0 | Train, validation, ID-test |
| moderate | $U[0, 0.2]$ | 0.05 | $U[0, 0.15]$ | Train, validation, ID-test; OOD-atmosphere |
| severe | $U[0.2, 0.35]$ | 0.10 | $U[0.15, 0.30]$ | Held-out only |

For splits that list two levels (light and moderate), the level of an episode is drawn uniformly. The sign of $\bar W$ is random (section C of the appendix lists this as a difference from the written specification).

## 4.4 Uncertainty

Each vehicle parameter $p \in \{m, I, k_D, c_\omega\}$ and each atmosphere parameter $\{\rho_s, H\}$ is perturbed as $p = p_{nom}(1 + \delta)$ with $\lvert\delta\rvert$ drawn uniformly from a range and a random sign. Training and in-range evaluation use $\lvert\delta\rvert \le 0.2$; held-out conditions use $\lvert\delta\rvert \in [0.2, 0.4]$. Atmosphere anomaly layers have a count of 0 to 2 (training) or 1 to 3 (held-out), amplitudes up to 0.2 (training) or 0.2 to 0.4 (held-out), centres $U[0.2, 2.0]$ and widths $U[0.1, 0.3]$. Sensor noise is described in section 4.1.

## 4.5 Provisional parameters

**These are not validated physical limits or engineering specifications.** They are provisional values chosen to make an interesting, solvable educational control problem and are covered by the sensitivity analysis (section 6.8).

| Parameter | Value | Rationale |
|---|---|---|
| $T_{max}$ (thrust-to-weight) | 2.0 | Above 1 so that the vehicle can decelerate; hover throttle is 0.5 |
| $\tau_{max}$ | 0.5 | Finite attitude authority |
| Nominal $(m, I, k_D, c_\omega, \rho_s, H)$ | $(1, 1, 0.3, 0.2, 1, 1)$ | Drag noticeable but not dominant |
| Touchdown speed $v_{soft}$ | 0.10 | Requires active braking |
| Pad half-width $d_{pad}$ | 0.05 | Requires active lateral correction |
| Touchdown tilt and rate $\theta_{land}$, $\omega_{land}$ | 0.15, 0.3 | Near-upright arrival |
| Failure bounds $\theta_{max}$, $x_{bound}$, $t_{max}$ | 0.8, 2.5, 20 | End hopeless episodes |
| Soft tilt limit $\theta_{lim}$ | 0.5 | Soft constraint of C2 and the violation metric |
| Descent reference | $v_{z,ref}(z) = -\max(0.05, 0.3 z)$ | Reference profile for tracking and rewards |

## 4.6 Episodes, outcomes and splits

The initial state is sampled uniformly: $x_0 \in [-0.5, 0.5]$, $z_0 \in [1.8, 2.2]$, $v_{x,0} \in [-0.1, 0.1]$, $v_{z,0} \in [-0.6, -0.4]$, $\theta_0 \in [-0.1, 0.1]$, $\omega_0 = 0$.

An episode ends in exactly one outcome. *Success (soft landing):* the vehicle reaches $z \le 0$ with $\lvert x \rvert \le d_{pad}$, $\lVert \mathbf{v} \rVert \le v_{soft}$, $\lvert\theta\rvert \le \theta_{land}$ and $\lvert\omega\rvert \le \omega_{land}$ at the interpolated touchdown state. *Hard touchdown:* reaching the ground violating any of these. *Tilt limit:* $\lvert\theta\rvert > \theta_{max}$. *Out of bounds:* $\lvert x\rvert > x_{bound}$. *Timeout:* $t \ge t_{max}$.

| Split | Wind levels | Atmosphere | Vehicle parameters | Seeds | Purpose |
|---|---|---|---|---|---|
| Train | light, moderate | $\lvert\delta\rvert \le 0.2$, 0 to 2 layers | $\lvert\delta\rvert \le 0.2$ | per-training-seed streams | C3, C4 training only |
| Validation | light, moderate | as train | as train | 50000 to 50049 | Learning curves, tuning, pilot |
| ID-test | light, moderate | as train | as train | 100000 to 100199 | In-distribution evaluation |
| OOD-wind | severe | as train | as train | 200000 to 200199 | Stronger wind |
| OOD-atmosphere | moderate | $\lvert\delta\rvert \in [0.2, 0.4]$ for $\rho_s$, $H$; 1 to 3 stronger layers | as train | 300000 to 300199 | Different atmosphere |
| OOD-combined | severe | as OOD-atmosphere | $\lvert\delta\rvert \in [0.2, 0.4]$ | 400000 to 400199 | Stress test |
| Calm-nominal | calm | nominal | nominal | 500000 to 500049 | Sanity check |

The seed ranges are pairwise disjoint (checked in code). The main experiment evaluates the four 200-episode test splits and calm-nominal (50 episodes). The specification text counts six test splits; the configuration defines the four listed above plus calm-nominal, with validation reserved for learning curves.

# 5. Controllers

All controllers implement `reset(seed)` and `act(observation) -> (action, diagnostics)` with normalized actions.

## 5.1 C1: cascaded PD/PID baseline

An outer PD law on $(x, v_x)$ produces a saturated desired tilt $\theta_{des}$ (limit 0.3). A PID law with anti-windup on the descent-rate error $v_z - v_{z,ref}(z)$ plus gravity feedforward, divided by $\cos\theta$, produces the throttle. An inner PD law on $(\theta - \theta_{des}, \omega)$ produces the torque. The gains were selected by a documented grid search (36 points) on calm-nominal conditions using validation seeds, with the rule "highest success rate, ties broken by lower mean touchdown speed among successes, then lower mean control effort", and are frozen in `docs/FROZEN_CONFIG.md`.

## 5.2 C2: MPC-inspired controller

At each step the controller linearizes the **nominal** model (nominal parameters, zero wind, no anomaly layers) about the current observation $\hat s_k$ and the previous applied action $u_{k-1}$, using analytic Jacobians, and discretizes it with a zero-order hold through the matrix exponential, giving $s_{i+1} \approx A_k s_i + B_k u_i + c_k$. It solves

$$\min_{u, s, \epsilon \ge 0} \; \sum_{i=0}^{N-1}\Big[\lVert s_i - s_{ref,i}\rVert_Q^2 + \lVert u_i - u_{hover}\rVert_R^2 + \lVert u_i - u_{i-1}\rVert_{R_\Delta}^2\Big] + \lVert s_N - s_{ref,N}\rVert_P^2 + \lambda_\epsilon \mathbf{1}^\top \epsilon$$

subject to $s_0 = \hat s_k$, the linear dynamics, the action box (hard), $\lvert\theta_i\rvert \le \theta_{lim} + \epsilon_{\theta,i}$ and $z_i \ge z_{floor} - \epsilon_{z,i}$ (soft), where the reference profile is $x_{ref} = 0$, $v_{z,ref}(z)$ as in section 4.5 and $\theta_{ref} = 0$, and the terminal weight $P$ is the solution of the discrete algebraic Riccati equation at the nominal hover. The horizon is $N = 20$; the weights $q = [4, 1, 2, 2, 4, 0.2]$, $r = [0.1, 0.1]$, $r_\Delta = [0.2, 0.2]$ and $\lambda_\epsilon = 1000$ were chosen by a candidate comparison on calm-nominal conditions with validation seeds. The altitude floor is $z_{floor} = -0.05$: the specification's original constraint $z_i \ge 0$ made touchdown unreachable in tuning (the optimizer hovered above the pad), a decision recorded in the specification's decisions log.

It is called "MPC-inspired" because it solves **one convex QP per step on a linearization**, not a nonlinear MPC, and it does not know the wind or the true parameters. The QP is built once with CVXPY parameters (disciplined parametrized programming) and solved with Clarabel [@diamond2016cvxpy; @goulart2024clarabel]. If the solve fails or returns a non-finite or out-of-box action, the controller uses the shifted previous plan, and if no plan is left, the C1 action. Every fallback is reported in the diagnostics.

## 5.3 C3: standalone PPO

Stable-Baselines3 PPO [@raffin2021sb3] with separate policy and value networks of two hidden layers of 64 tanh units, observation normalization with running statistics, and an action $a \in [-1, 1]^2$ mapped affinely to the action box. Starting hyperparameters are SB3 defaults (learning rate $3 \cdot 10^{-4}$, 2048 steps per update, batch size 64, 10 epochs, $\gamma = 0.99$, GAE $\lambda = 0.95$, clip range 0.2, entropy coefficient 0, value coefficient 0.5); the pilot may adjust a documented, limited set (clip range, reward normalization) and the values are then frozen. Evaluation uses deterministic actions (the policy mean).

## 5.4 C4: hybrid MPC and residual PPO

The hybrid corrects the **normalized output of C2** (an output-level residual in the family of [@silver2018residual; @jeon2025residualmpc]):

$$u_k = \mathrm{clip}_U\big(u_{base,k} + \beta \odot a_k\big), \qquad a_k = \mathrm{clip}\big(\pi_\theta(o_{res,k}), -1, 1\big), \qquad \beta = \rho_\beta\,(1, 2).$$

The residual is two-dimensional, one component per action channel. The scale is a fixed, non-learned fraction $\rho_\beta$ of each channel's range (throttle range 1, torque range 2), so the default $\rho_\beta = 0.2$ gives $\beta = (0.2, 0.4)$. The policy output is explicitly clipped to $[-1, 1]$ *before* scaling, so $\lvert\beta_i a_i\rvert \le \beta_i$ by construction, whatever the policy does. Order of operations per control step:

1. Observe $o_k$.
2. Compute $u_{MPC,k}$ with C2.
3. Validate: if the solve failed or the output is invalid, C2's fallback chain provides the base action; the validated result is $u_{base,k}$ and a flag records whether a fallback was used.
4. Residual: build $o_{res,k}$, which contains $u_{base,k}$, and compute $a_k$.
5. Combine $u_{raw,k} = u_{base,k} + \beta \odot a_k$.
6. Project onto the action box; if the result is not finite, use $u_{base,k}$ instead and log the event.
7. Log the base action, residual, scaled residual, whether the clip was active and the fallback flags.

The final clip guarantees only that the action stays in the box. It does **not** guarantee that state constraints hold, and there is no formal stability or recursive-feasibility guarantee. The applied action is fed back to the MPC as its previous action.

*Residual observation.* $o_{res} = [o_k, \; u_{base,k}, \; \hat s_{k+1|k}, \; \phi_k]$ with the seven observation components, the two base-action components, the six components of the MPC's one-step prediction and a binary fallback flag $\phi_k$ (16 numbers). Without the MPC features (an ablation) it is the observation plus the flag (8 numbers). The flag is always part of the input in the implementation. If a fallback was used, the one-step prediction comes from the nominal model applied to $u_{base,k}$.

*Initialization.* The weights and bias of the final layer of the policy-mean head are set to zero, so that the deterministic output at initialization is $a = 0$ and $u_k = u_{base,k}$ exactly, following [@silver2018residual]. The value network uses the default initialization. The initial log standard deviation is $\log\sigma_0$ (default $\sigma_0 = 0.1$), so stochastic *training* actions vary around the base action from the start; evaluation is deterministic. A unit test checks the equality with C2 at initialization.

*Selection of $\rho_\beta$.* The a priori default is $\rho_\beta = 0.2$ (large enough to matter, small enough that the MPC remains dominant; not derived from any reference). The pilot trains candidates $\rho_\beta \in \{0.05, 0.1, 0.2, 0.5\}$ with 3 seeds at a reduced budget and selects the value on the **validation split only**: highest validation success rate, with ties within one Wilson half-width broken in favour of the smaller $\rho_\beta$. The selected value is frozen before the main experiments; all candidates are later reported on the test splits as exploratory results.

## 5.5 Shared reward and tuning budgets

C3 and C4 share the reward (per control step, scaled by $\Delta t$)

$$r_k = -\Delta t\Big(w_x \lvert x \rvert + w_v \lVert \mathbf{v} - \mathbf{v}_{ref}(z) \rVert + w_\theta \lvert\theta\rvert + w_u \lVert u - u_{hover}\rVert^2 + w_c \mathbb{1}[\lvert\theta\rvert > \theta_{lim}]\Big),$$

with weights $(w_x, w_v, w_\theta, w_u, w_c) = (1, 1, 0.5, 0.05, 1)$, plus a terminal bonus of 10 on success, a penalty of 10 on any failure and a shaped touchdown-quality term (miss distance and speed relative to their thresholds, each capped). The weights are configuration values, reported and fixed. **Evaluation uses only the task metrics of section 6.7, never the reward.**

Tuning is limited to the pilot and to validation seeds: C1 gains and C2 weights by the candidate comparisons above, C3 and C4 by the same limited, documented pilot budget. This addresses the risk that unequal tuning effort favours one controller; the realized budgets are `[pending: pilot]`.

Optional controllers C5 (LQR) and C6 (MPC with disturbance estimation) are started only after C1 to C4 are complete and would be labelled as secondary; they are not part of this draft.

# 6. Experimental methodology

## 6.1 Design

Four controllers $\times$ the test splits of section 4.6 $\times$ matched evaluation episodes. C1 and C2 are deterministic functions of the test condition. C3 and C4 are evaluated **for each independent training seed**, using the final checkpoint (best-on-validation results, if reported, are labelled as such), with deterministic actions.

## 6.2 Independent training seeds and evaluation episodes

The two levels of $n$ are always reported separately and evaluation episodes are never counted as independent training replicates.

- **Level L1, independent training seeds:** the number of separately trained C3 and C4 models. Target 10 (seeds 0 to 9) with 1,000,000 environment steps each; fallback 500,000 steps and/or 5 seeds if measured throughput makes the target impractical. Actual seeds, steps per seed and the target-versus-fallback decision with its throughput justification: `[pending: compute budget decision, main manifest]`.
- **Level L2, evaluation episodes:** 200 per test split (50 for calm-nominal), with the seed ranges of section 4.6, disjoint from training and validation.

## 6.3 Matched test conditions

For a given evaluation seed, every controller faces exactly the same initial state, true parameters, wind realization, gust timing and sensor-noise sequence: independent random streams are derived from the episode seed by named `SeedSequence` children (initial state, parameters, turbulence, gusts, sensor noise, wind). This makes paired comparisons possible.

## 6.4 Pilot and frozen configuration

A pilot with 3 seeds at 100,000 steps, evaluated on validation seeds only, is used to tune C1 gains, C2 weights, C3 and C4 hyperparameters, to select $\rho_\beta$ and, once, to confirm the provisional thresholds. Pilot results are never mixed with main results. The settings are then frozen in `docs/FROZEN_CONFIG.md` and committed **before** the main experiments run. Frozen values: `[pending: pilot]`.

## 6.5 Statistical analysis plan

**Units of analysis.** C1 and C2 have no training seeds, so the evaluation episode is the unit. For C3 and C4, any claim about the *method* must account for variation between independently trained policies (L1). Conditional on one trained policy, episode-level results describe *that* policy only and are reported per seed, descriptively.

**Primary and secondary outcomes.** Primary, over all episodes: success, failure category, terminal miss distance $\lvert x\rvert$ and terminal speed $\lVert \mathbf{v} \rVert$ at termination, tracking errors, control effort and constraint violations. Secondary, conditional on touchdown: pad miss distance, touchdown speed and attitude. Paired comparisons of secondary metrics use only episodes where **both** controllers touched down; the number and proportion of excluded pairs, split by which controller failed to touch down, is reported, together with a discussion of the selection bias that conditioning on an outcome the controllers affect can introduce.

**Descriptive statistics.** Mean, standard deviation, median and interquartile range of every metric; for C3 and C4 also the across-seed mean $\pm$ SD of per-seed means next to the across-episode spread. Success rates with Wilson 95% intervals [@wilson1927probable] (episode level; per seed for learned controllers). The interquartile mean (IQM) is the mean of the middle 50% of the sorted values, with fractional weights at the cut points when the count is not a multiple of four [@agarwal2021precipice].

**Intervals that respect the hierarchy.**

- *C1 vs. C2:* paired bootstrap over episodes (10,000 resamples, the same resampled indices for both controllers; percentile interval).
- *Learned controllers, primary:* the per-seed mean metric over the 200 matched episodes is computed for each seed; seeds are resampled with replacement within each split (stratified, as in [@agarwal2021precipice]); the mean and IQM are reported with 95% percentile intervals.
- *Learned controllers, sensitivity:* a two-stage bootstrap resamples seeds, then episodes within each resampled seed with the same episode indices for every controller in the comparison. This is a **hierarchical sensitivity analysis**: it checks whether the conclusions change when episode-level resampling variation is added to the seed-level variation. It is not claimed to be conservative or to bound the true variance in either direction; if it disagrees materially with the primary interval, both are reported and the disagreement is discussed. The scheme is this project's own design; the bootstrap is cited only as a general reference [@efron1994bootstrap; @davison1997bootstrap].
- *Learned vs. non-learned (C4 vs. C2, C3 vs. C2):* the per-seed paired difference $d_s = \text{metric}(\text{learned}, s) - \text{metric}(\text{C2})$ on the identical episodes; inference across seeds on $\{d_s\}$ with a bootstrap interval, a sign-flip permutation test (exact enumeration for up to 16 seeds, otherwise 10,000 random sign patterns with the $(1 + k)/(1 + B)$ correction) and, alongside, the Wilcoxon signed-rank test with Pratt's zero handling [@wilcoxon1945individual; @pratt1959remarks].
- *Learned vs. learned (C4 vs. C3):* training seeds of different methods are not naturally paired, so they are two independent groups of seeds evaluated on the identical episode set; the interval is a bootstrap of the difference of seed-level means (seeds resampled independently within each group), the test is a two-sided Mann-Whitney U test, Welch's t-test is a sensitivity check, and the probability of improvement is reported [@agarwal2021precipice].
- *Small-seed caveat:* with 5 seeds (the fallback) an exact two-sided seed-level test cannot reach $p < 0.05$: the smallest attainable $p$ is $2/2^5 = 0.0625$ for the signed-rank and sign-flip tests and $2/\binom{10}{5} \approx 0.0079$ for a 5-versus-5 Mann-Whitney test, so paired seed-level comparisons are then reported as estimates with intervals. The minimum attainable $p$ is written next to every seed-level test.

**Paired binary outcomes.** McNemar's exact test (exact binomial on the discordant pairs) [@mcnemar1947note] for C1 vs. C2 at the episode level and for each learned seed against C2 or C1, reported per seed and descriptively; method-level claims for learned controllers use the seed-level procedures above on per-seed success rates. The number of discordant pairs is always reported.

**Paired continuous outcomes.** The estimand is pre-specified in `docs/FROZEN_CONFIG.md` and the primary procedure follows it; it is not switched after seeing the data.

| Estimand | Primary procedure | Sensitivity analyses |
|---|---|---|
| Mean paired difference (default) | Paired mean difference with bootstrap 95% interval; paired sign-flip permutation test of the mean | Paired t-test; Wilcoxon (Pratt); 20%-trimmed-mean difference |
| Location shift (pre-specified for heavy-tailed metrics) | Wilcoxon signed-rank test with Hodges-Lehmann estimate and interval | Sign test; permutation test of the mean |
| Median of paired differences | Exact sign test with an interval for the median difference | Wilcoxon (Pratt) |

Assumption checks (histogram or Q-Q plot of the paired differences, skewness and tail behaviour) accompany every paired comparison; a violated assumption is stated and the sensitivity analyses get equal prominence. The proportion of zero paired differences and the number of tied absolute differences are reported. Wilcoxon procedures use Pratt's method for zeros, with the `wilcox` and `zsplit` methods as sensitivity analyses; sign tests drop zeros and the number dropped is reported.

**Consistency (H4).** Bootstrap intervals for differences of SD and IQR at the appropriate level (episodes for one policy; seed-level aggregates across seeds).

**Constraint adherence (H5).** An episode counts as a violation if $\lvert\theta\rvert > \theta_{lim} = 0.5$ at any step. A one-sided non-inferiority test at $\alpha = 0.025$ is used **only if** a margin $\delta_{NI}$ has been justified and frozen before the main runs (section 6.6). The hypothesis table applies a seed-level sign-flip test to the per-seed violation rates shifted by the margin; the statistics module also provides Tango's score test for paired episode-level proportions [@tango1998equivalence], available for per-policy descriptive use. Without a justified margin, H5 is reported descriptively as a difference of violation rates with a seed-level bootstrap interval, and no non-inferiority claim is made.

**Multiplicity and reporting.** The Holm-Bonferroni step-down correction [@holm1979simple] is applied across the confirmatory family H1 to H5 (H5 only if its margin was justified; the one-sided p-value enters doubled). Ablations, sensitivity analyses and per-seed episode-level tests are labelled exploratory or descriptive. The significance level is 0.05, two-sided except for the one-sided H5 test; effect sizes and intervals always accompany p-values. Every number states the number of independent training seeds and of evaluation episodes separately, the analysis level (L1 or L2) and the test used. Null and negative findings appear in the main results.

## 6.6 Non-inferiority margin for H5

No default margin is used. The justification, written and frozen before the main runs, has three parts. (1) *Practical relevance:* the largest increase in episode-level violation rate that would still be acceptable in this educational benchmark (no real-world safety meaning). (2) *Measurability:* the margin must exceed what the planned evaluation can resolve; from the pilot's discordance rate between C2 and C4, a power calculation for the paired non-inferiority test gives the number of episodes and seeds needed for 80% power at one-sided $\alpha = 0.025$ (for example, with about 6% discordant pairs, 200 paired episodes give a 95% interval half-width of roughly 3.4 percentage points, so a margin of 2 points would be unresolvable). (3) *Precedent:* general non-inferiority guidance specifies the margin in the protocol as the largest difference judged acceptable and requires its choice to be justified [@ich1998e9]. That guidance concerns clinical trials; its applicability here is limited. If no defensible margin can be set, H5 is downgraded to descriptive. Margin and justification: `[pending: pilot]`.

## 6.7 Per-episode metrics

Success; failure category (hard touchdown, tilt limit, out of bounds, timeout); terminal miss distance and terminal speed (all episodes); pad miss distance, touchdown speed ($\lVert\mathbf{v}\rVert$, $v_x$, $v_z$) and touchdown attitude ($\lvert\theta\rvert$, $\lvert\omega\rvert$) (touchdown only); RMS of $x$ and of $\mathbf{v} - \mathbf{v}_{ref}$ over the episode; control effort $\sum \lVert u - u_{hover}\rVert^2 \Delta t$; control smoothness $\sum \lVert u_k - u_{k-1}\rVert^2$; fraction of steps with $\lvert\theta\rvert > \theta_{lim}$; for C4, the mean absolute scaled residual per channel, the fraction of steps with a residual at its bound and the fraction with an active output clip; wall-clock time per control step (mean and 95th percentile), MPC solve time and fallback count; for C3 and C4, steps to reach the success threshold (validation success rate) and the normalized trapezoidal area under the learning curve.

## 6.8 Ablations and sensitivity analysis

Ablations, in priority order and run when computationally practical, all exploratory with reduced budgets that are always reported: residual scale $\rho_\beta \in \{0.05, 0.1, 0.2, 0.5\}$; residual observation with versus without $u_{MPC}$ and the MPC prediction; zero-initialized versus default-initialized residual layer; MPC horizon $N \in \{10, 20, 30\}$ (C2 and C4); actuator lag on or off.

Sensitivity of the provisional parameters, also exploratory: the saved touchdown states of the main experiment are re-scored under $v_{soft} \in \{0.05, 0.10, 0.20\}$ and $d_{pad} \in \{0.025, 0.05, 0.10\}$ without re-simulation, to show whether rankings change; the frozen controllers are evaluated without retraining at $T_{max} \in \{1.5, 2.0, 2.5\}$ on ID-test seeds; and $k_D$ and $\rho_s$ sweeps are run on ID-test seeds.

## 6.9 Compute reporting

A table reports hardware, operating system, Python and package versions [@harris2020numpy; @virtanen2020scipy; @ansel2024pytorch2; @raffin2021sb3; @diamond2016cvxpy; @goulart2024clarabel; @towers2024gymnasium], training wall-clock time per seed, evaluation time, per-step controller cost and total CPU-hours actually spent. Results tables and figures are produced with pandas and Matplotlib [@mckinney2010pandas; @hunter2007matplotlib]; the optional dashboard uses Streamlit. Contents: `[pending: compute table of the main experiment]`.

# 7. Results

**All values in this section are `[pending]`.** Each table caption lists the analysis that fills it. Every table and figure will state the number of independent training seeds ($n_{seeds}$) and of evaluation episodes ($n_{ep}$) separately, the test used and whether the comparison is paired.

## 7.1 Main comparison on ID-test

*Primary, all episodes.* Filled by the `success_rates`, `failure_categories` and `descriptive` tables of `results/summaries/main/` and the hypothesis rows `H1:id_test`, `H4:terminal_miss.sd`, `H4:terminal_miss.iqr`, `H4:terminal_speed.sd`, `H4:terminal_speed.iqr`.

| Controller | $n_{seeds}$ | $n_{ep}$ | Success rate (Wilson 95% CI) | Terminal miss, mean $\pm$ SD | Terminal speed, mean $\pm$ SD |
|---|---|---|---|---|---|
| C1 baseline | n/a | `[pending]` | `[pending]` | `[pending]` | `[pending]` |
| C2 MPC-inspired | n/a | `[pending]` | `[pending]` | `[pending]` | `[pending]` |
| C3 PPO | `[pending]` | `[pending]` | `[pending]` | `[pending]` | `[pending]` |
| C4 hybrid | `[pending]` | `[pending]` | `[pending]` | `[pending]` | `[pending]` |

*Secondary, conditional on touchdown* (`descriptive` table, touchdown metrics; excluded-pair counts from `comparisons`): pad miss distance, touchdown speed and attitude as mean $\pm$ SD, median and IQR, with the number of excluded pairs per comparison and a note on selection bias: `[pending]`.

## 7.2 Robustness: ID to held-out degradation

Filled by `success_rates` for `ood_wind`, `ood_atmos` and `ood_combined` against `id_test` and by hypothesis row `H2` (and `H2s` for the secondary touchdown-error drop).

| Controller | Success, ID-test | Success, OOD-wind | Success, OOD-atmosphere | Success, OOD-combined | Drop, ID to OOD |
|---|---|---|---|---|---|
| C1 baseline | `[pending]` | `[pending]` | `[pending]` | `[pending]` | `[pending]` |
| C2 MPC-inspired | `[pending]` | `[pending]` | `[pending]` | `[pending]` | `[pending]` |
| C3 PPO | `[pending]` | `[pending]` | `[pending]` | `[pending]` | `[pending]` |
| C4 hybrid | `[pending]` | `[pending]` | `[pending]` | `[pending]` | `[pending]` |

## 7.3 Consistency

Filled by the `descriptive` table (SD, IQR, across-seed SD) and the H4 rows. SD and IQR differences with 95% intervals, hybrid minus MPC-inspired, at the appropriate level: `[pending]`.

## 7.4 Constraint adherence and failure modes

Filled by `failure_categories`, the `soft_violation_fraction` rows of `descriptive` and hypothesis row `H5` (descriptive unless a margin was frozen). Violation rates, failure-mode breakdown per controller and split, and the H5 result with its margin and the number of discordant pairs: `[pending]`.

## 7.5 Sample efficiency

Filled by `learning_efficiency` and `learning_curves` and the hypothesis rows `H3:steps_to_threshold` and `H3:auc`. Learning curves of validation success rate (mean and interval across independent training seeds), steps to threshold with the number of censored seeds, and area under the curve: `[pending]`.

## 7.6 Compute cost

Filled by the `compute` table and `environment.json`. Per-step controller time (mean and 95th percentile), MPC solve time, training wall-clock per seed, total CPU-hours: `[pending]`. A benchmark of a different machine is reported in appendix B and is not a result of this experiment.

## 7.7 Ablations (exploratory)

Filled by the `ablation_effects` table of `results/summaries/ablations/` (and of the pilot). One row per ablation level with $n_{seeds}$, $n_{ep}$, budget and the effect with interval: `[pending]`.

## 7.8 Sensitivity to provisional parameters (exploratory)

Filled by `sensitivity_thresholds` and `sensitivity_sweeps` of `results/summaries/sensitivity/`. Whether the controller ranking changes under the re-scored thresholds and the $T_{max}$, $k_D$ and $\rho_s$ sweeps: `[pending]`.

# 8. Discussion

This section is written after the results exist. The structure is fixed now so that the discussion cannot be steered by the data.

1. *What the evidence does and does not show for the research question,* in terms of the pre-specified robustness and consistency measures, including null or negative results: `[pending]`.
2. *Where residual corrections helped or hurt,* by split and by failure mode, and how much residual authority was used (mean scaled residual and fraction at the bound): `[pending]`.
3. *Relation to robotics-domain findings* [@silver2018residual; @johannink2019residual; @jeon2025residualmpc]: agreement or disagreement is discussed as consistency with prior *methodological* observations, never as cross-domain confirmation: `[pending]`.
4. *Practical trade-offs:* the computational cost of the MPC in the training and evaluation loop against any change in performance: `[pending]`.

# 9. Limitations and threats to validity

- **Construct validity.** The physics is a toy: constant mass, no aerodynamic moments, no propellant or engine dynamics, no 3D effects. The disturbances are simplified, normalized approximations: the first-order turbulence filter and the other wind values are not validated atmospheric data, and no turbulence standard is cited. The thresholds and parameters are provisional. Results do not transfer to real vehicles.
- **The controllers.** C2 is a single-QP linearized scheme, not state-of-the-art nonlinear MPC. The bounded residual of C4 has no formal stability or state-constraint guarantee; output clipping keeps only the action inside its box.
- **Internal validity.** Tuning-effort imbalance (C1 and C2 are tuned by small candidate comparisons on calm conditions; C3 and C4 by a limited pilot), reward-shaping choices, and pilot-phase threshold selection. The altitude floor of C2 was set by a recorded decision after the original constraint made touchdown unreachable.
- **Statistical validity.** 5 to 10 independent training seeds limit the power of between-seed comparisons; at 5 seeds exact seed-level tests cannot reach $p < 0.05$. Ablations, sensitivity analyses and per-seed tests are exploratory, and the confirmatory family is corrected for multiplicity. Conditioning on touchdown can bias secondary metrics. The two-stage bootstrap is a sensitivity analysis without a conservativeness claim.
- **External validity.** No transfer to real systems is claimed. The primary methodological references come from robotics domains (manipulation and humanoid locomotion) and are not evidence about descent control.
- **Non-inferiority.** The margin logic is adapted from clinical-trial guidance whose applicability to simulation is limited; H5 is descriptive without a justified margin.

# 10. Conclusion and future work

An answer to the research question, limited to the evidence obtained, will be written after the experiments: `[pending]`. Future work: the optional C5 and C6 controllers, richer but still educational disturbance models, constrained or safe RL variants, and more independent training seeds if compute allows.

# 11. Reproducibility statement

- Repository: https://github.com/Flotrpy/Aero-RLMPC (release tag and commit of the evaluated code: `[pending]`).
- Configuration: the YAML files in `configs/` and the frozen settings in `docs/FROZEN_CONFIG.md` (`[pending: pilot]`); each run records a configuration hash, git commit, package versions and hardware in its manifest.
- Seeds: training seeds 0 to 9; evaluation seed ranges as in section 4.6; all disjoint and checked in code. Training episodes use a separate seed stream that cannot fall in an evaluation range.
- Hardware, operating system, package versions and CPU-hours actually used: `[pending]`.
- Commands: PowerShell commands to re-run training, evaluation, analysis, figures and the dashboard are in `docs/REPRODUCIBILITY.md` and `docs/RUNNING_EXPERIMENTS.md`; every table and figure can be rebuilt from the committed summary tables.
- Which runs, if any, were incomplete or used the fallback budget: `[pending]`.

# 12. References

References are produced from `references.bib` (see `paper/README.md`). Only entries verified against original sources are included; the audit, including the entry that was removed, is in `docs/REFERENCES.md`. Streamlit has no entry because no official citation was found.

::: {#refs}
:::

# Appendix A. Pending-slot map

| Slot | Section | Analysis or file that fills it |
|---|---|---|
| Training seeds, steps, budget decision | 1, 6.2 | `docs/COMPUTE_BUDGET.md`; `experiment_manifest.json` (`training.seeds_completed`) |
| Frozen settings, margin | 6.4, 6.6 | Pilot tables `pilot_selection`, `ablation_effects`; `docs/FROZEN_CONFIG.md` |
| Success rates, failure categories, descriptive statistics | 7.1 to 7.4 | `success_rates`, `failure_categories`, `descriptive` (main) |
| H1 to H5 tests and Holm-adjusted p | 1, 7.1 to 7.5 | `hypothesis_tests` (main) |
| Paired comparisons, per-seed tests | 7.1, 7.3 | `comparisons`, `per_seed_tests` (main) |
| Learning curves, steps to threshold, AUC | 7.5 | `learning_efficiency`, `learning_curves` |
| Compute and hardware | 6.9, 7.6 | `compute`, `environment.json` |
| Ablations | 7.7 | `ablation_effects` (ablations) |
| Sensitivity | 7.8 | `sensitivity_thresholds`, `sensitivity_sweeps` (sensitivity) |
| Discussion and conclusion | 8, 10 | Written from the above, after the results exist |

# Appendix B. Sanity-tuning and benchmark figures already committed (not results)

These come from files already in the repository. They are sanity checks of the tuning and timing stages on validation seeds or from a benchmark, **not** results of the experiments and not evidence for any hypothesis. Values are copied exactly.

**Sanity tuning on calm-nominal conditions, validation seeds 50000 to 50049 (50 episodes).**

| Controller | Setting | Successes | Mean touchdown speed (successes) | Mean control effort | File |
|---|---|---|---|---|---|
| C1 selected gains (rank 1 of 36) | `kp_x` 0.15, `kd_x` 0.6, `kp_v` 1.0, `ki_v` 0.1 | 50 of 50 | 0.03147685528018845 | 0.29295929644263197 | `results/summaries/baseline_tuning.csv` |
| C2 selected weights (`descent_soft`, altitude floor -0.05) | $q = [4, 1, 2, 2, 4, 0.2]$ | 50 of 50 | 0.029810600637217376 | 0.7792894517673972 | `results/summaries/mpc_tuning.csv` |
| C2 with the original floor 0 (`spec_floor`) | $q = [4, 1, 2, 4, 4, 0.2]$ | 0 of 50 | not defined | 1.16503648870421 | `results/summaries/mpc_tuning.csv` |

Because C1 and C2 saturate on calm conditions (50 of 50), these tuning stages say nothing about disturbed or held-out conditions.

**Throughput benchmark of 2026-12-03** (`results/benchmarks/throughput.json`): a Linux x86_64 container with 4 CPU cores, Python 3.12.3, one worker, one torch thread. It is not the author's computer and not the machine of the experiments.

| Quantity | Value |
|---|---|
| C1 rollout, environment steps per second (5 calm-nominal validation episodes) | 1443.3318329606263 |
| C2 rollout, environment steps per second (5 calm-nominal validation episodes, 1187 steps) | 147.8338068215641 |
| C2 solve time per step, mean (seconds) | 0.005840599143213653 |
| C2 solve time per step, 95th percentile (seconds) | 0.008674967100114374 |
| C3 training, environment steps per second (4096 steps) | 559.086808060253 |
| C4 training, environment steps per second (2048 steps) | 132.48322168955661 |

# Appendix C. Differences between the written specification and the implementation

The specification is frozen at v1.0; these points describe what the code does where the specification text is more general.

1. *Sign of wind and parameter offsets.* The specification writes $\bar W \sim U[0, 0.1]$ and similar ranges; the implementation draws a magnitude from the range and a random sign for the mean wind, the gust amplitude and every relative parameter offset.
2. *Fallback flag.* The specification appends the fallback flag to the residual observation only when a fallback was used; the implementation always includes it (16 inputs, or 8 without the MPC features).
3. *Test splits.* The specification counts six test splits; the configuration has four 200-episode test splits and the 50-episode calm-nominal split.
4. *Tuning conditions.* C1 and C2 are tuned under calm-nominal conditions using validation seeds (50000 to 50049), not the calm-nominal seed range 500000 to 500049, which stays untouched for the sanity check.
5. *H5 operationalization.* A violation is any step with $\lvert\theta\rvert > 0.5$; the confirmatory test is seed-level.
6. *Bibliography.* The bibliography is in `paper/references.bib`; see `docs/REFERENCES.md` for the entry that was removed and the corrections found.
