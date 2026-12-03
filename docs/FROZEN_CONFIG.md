# Frozen configuration

Everything below is frozen after the pilot and committed before the main experiments run ([SPECIFICATION.md](SPECIFICATION.md) sections 8.5, 9.2.5 and 9.2.6). Items marked `[pending: pilot]` are decided on validation seeds only. Items with a value are already frozen in the repository.

## C1 baseline gains

Currently frozen (`configs/controllers/baseline.yaml`, grid search on calm-nominal validation seeds, 2026-12-02):

| Gain | Value |
|---|---|
| kp_x, kd_x | 0.15, 0.6 |
| max_tilt_command | 0.3 |
| kp_v, ki_v, integral_limit | 1.0, 0.1, 0.5 |
| kp_theta, kd_theta | 8.0, 4.0 |

Open question for the pilot: success is saturated on calm conditions, so the tie-break picked the least aggressive gains. Re-tune C1 with disturbances on, on validation seeds? Decision: [pending: pilot]

## C2 MPC weights

Frozen (`configs/controllers/mpc.yaml`, candidate comparison on calm-nominal validation seeds): horizon 20, q = [4, 1, 2, 2, 4, 0.2], r = [0.1, 0.1], r_delta = [0.2, 0.2], slack 1000, altitude floor -0.05. Re-check on validation seeds with disturbances: [pending: pilot]

## C3 and C4 hyperparameters

Current provisional values (`configs/controllers/ppo.yaml`, `hybrid.yaml`): learning rate 3e-4, n_steps 2048, batch 64, 10 epochs, gamma 0.99, GAE lambda 0.95, clip range 0.2, entropy 0, value coefficient 0.5, 2x64 tanh networks, observation normalization on, reward normalization off.

| Item | Frozen value |
|---|---|
| Learning rate (constant; schedules are not implemented) | [pending: pilot] |
| Clip range | [pending: pilot] |
| Reward normalization | [pending: pilot] |
| Other PPO settings | [pending: pilot] |

## Residual settings (C4)

| Item | Frozen value |
|---|---|
| rho_beta selection rule | highest validation success rate; ties within one Wilson half-width go to the smaller rho_beta (spec 6.1 C4.6). Candidates {0.05, 0.1, 0.2, 0.5} |
| Selected rho_beta | [pending: pilot] |
| sigma0 | [pending: pilot] (provisional 0.1) |
| Residual head initialization | zero (spec 6.1 C4.5) |

## Thresholds

| Item | Frozen value |
|---|---|
| Landing thresholds (pad half width, soft speed, tilt, rate) | 0.05, 0.10, 0.15, 0.3 now; one-time confirmation [pending: pilot] |
| Success threshold for steps to threshold (`analysis.success_threshold`) | [pending: pilot] (provisional 0.8) |

## Per-metric estimands

Default is the mean paired difference (`analysis.estimands: {}`). Metrics pre-specified otherwise (location shift or median), with reasons: [pending: pilot]

## Non-inferiority margin (H5)

Margin and written justification (practical relevance, measurability from the pilot discordance rate, precedent): [pending: pilot]. Without a justified margin, H5 is reported descriptively.

## Budget decision

`budget:` in `configs/experiments/main.yaml`, recorded in [COMPUTE_BUDGET.md](COMPUTE_BUDGET.md): [pending: pilot]
