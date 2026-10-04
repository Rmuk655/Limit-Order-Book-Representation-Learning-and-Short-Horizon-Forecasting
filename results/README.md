# Results

- `tables/` — machine-readable metrics behind report tables (e.g. `baselines.json`).
- `figures/` — lightweight final figures.
- `runs/<model>_h<horizon>_L<levels>_T<window>_<timestamp>/metrics.json` — one per training run
  (config, training curve, per-test-day metrics). Model checkpoints (`*.pt`) are git-ignored.
