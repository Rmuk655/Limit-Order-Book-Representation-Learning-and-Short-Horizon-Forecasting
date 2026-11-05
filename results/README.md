# Results

- `tables/` — machine-readable metrics behind report tables (e.g. `baselines.json`).
- `figures/` — lightweight final figures.
- `runs/<model>_h<horizon>_L<levels>_T<window>_<timestamp>/metrics.json` — one per training run
  (config, training curve, per-test-day metrics). Model checkpoints (`*.pt`) are git-ignored.
- `seeds_server/` — per-seed outputs of the multi-seed reruns done on the institute GPU server (DeepLOB Setup 2 and
  leave-one-stock-out seeds 123-126, LOBSTER transfer seeds 43-45, RQ3 sweeps seeds 1234-1237, Captum attributions seeds
  124-126). Checkpoints (`*.pt`) and label dumps stay on the server only. Launch scripts: `run_seeds.sh`, `run_seeds_extra.sh`.
- `tables/seed_aggregate/` — mean ± sample std (ddof=1) over seeds, built by `python scripts/aggregate_seeds.py`
  (`seed_aggregate.md` has all tables in one file). The original LOBSTER seed-42 run is excluded because it predates the
  `input_scaling` protocol column.
