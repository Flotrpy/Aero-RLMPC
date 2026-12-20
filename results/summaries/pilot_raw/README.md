# Pilot raw results (2026-12-16 to 2026-12-19)

Lightweight outputs of the pilot sweep: per-run configs, manifests, learning
curves and evaluation results for 27 runs (nominal, clip_range=0.1,
norm_reward=true, rho_beta=0.05/0.1/0.5; PPO and hybrid; seeds 0-2).
Per-run configs, manifests and learning curves are in `training/` (named so because `runs/` is gitignored). Model weights (.zip, .pkl) and checkpoint state are excluded.

The aggregate analysis (`--stage analyze`) has not been run yet:
`norm_reward=true/hybrid_seed2` is missing its 50,000-step evaluation
(the run was interrupted right after its 50k checkpoint and the resume did not
redo that evaluation), so seeds do not share one evaluation grid.
