# Results

- `tables/` — machine-readable metrics behind report tables (e.g. `baselines.json`).
- `figures/` — lightweight final figures.
- `runs/<model>_h<horizon>_L<levels>_T<window>_<timestamp>/metrics.json` — one per training run
  (config, training curve, per-test-day metrics). Model checkpoints (`*.pt`) are git-ignored.
- `translob/<run>/metrics.json` — TransLOB runs (5 horizons × 3 seeds, `scripts/train_translob.py`); `summary.csv` per horizon.
- `translob_figures/attention_*.png` and `tables/translob_attention_lookback.csv` — TransLOB attention maps and
  look-back per horizon, from the trained checkpoints (`python scripts/plot_translob_attention.py`).
