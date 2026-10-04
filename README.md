# Limit-Order-Book Representation Learning and Short-Horizon Forecasting

This is Project 13 for AI4403 AI in Finance at IIT Hyderabad (2026). We convert limit-order-book (LOB) snapshots into tensors and
sequences and forecast short-horizon mid-price movement, spread and volatility. The focus is on **which
representations, LOB levels and horizons carry stable predictive information**, and whether that information
**transfers across instruments**.

- Midterm report: [docs/midterm_report.pdf](docs/midterm_report.pdf) (LaTeX source: [docs/midterm_report.tex](docs/midterm_report.tex))
- Plan: [docs/PLAN.md](docs/PLAN.md)
- Datasets, papers and code links: [resources.txt](resources.txt)

## Setup

```bash
pip install -e ".[dev]"                  # installs the lobrl package + dependencies; use the CUDA build of torch from pytorch.org for a GPU
python scripts/download_data.py          # all; or e.g. `fi2010 papers`. FI-2010 (~1 GB unzipped), LOBench panel (56 MB), LOBSTER samples (~0.6 GB), papers
python -m pytest                         # sanity checks
```

`requirements.txt` lists the same dependencies for `pip install -r requirements.txt`.

## Reproduce

```bash
python scripts/baselines.py              # majority + OFI logistic regression -> results/tables/baselines.json
bash scripts/run_e1.sh                   # preliminary queue: baselines, DeepLOB/LSTM/MLP, level ablation (~5 h on an RTX 4050)
python scripts/train.py --config configs/fi2010_deeplob.yaml --set levels=5 window=50 horizon=50
```

Each training run writes `results/runs/<run>/metrics.json` (config, training curve, test metrics per day).

## Layout

Follows the course handbook's suggested repository standard (Appendix A).

```
README.md                    problem, setup, data instructions, headline results
pyproject.toml, requirements.txt
configs/                     experiment configuration files (YAML)
src/lobrl/                   reusable package (the benchmark artifact)
  data.py                    loaders (FI-2010, LOBSTER, LOBench), labels, purged splits, z-score, windowed dataset
  features.py                hand-crafted order-flow features (OFI, imbalance, micro-price)
  models.py                  DeepLOB (any number of levels), MLP, LSTM
scripts/                     download, baselines, train/evaluate, experiment queues
notebooks/                   exploratory analysis only
tests/                       sanity checks for transformations and financial identities
data/README.md               source, license, download/preparation instructions (data itself is git-ignored)
results/                     machine-readable metrics and lightweight final figures/tables
docs/                        plan, midterm report (.tex + .pdf)
```

## Conventions

- Snapshot columns per level: `[ask_price, ask_volume, bid_price, bid_volume]`.
- Labels: `0 = up, 1 = stationary, 2 = down`.
- Splits are always chronological, with a purge gap of `window + horizon`.

## Team

Krishnan, Karthikay, Adishesh

## LLM usage

As the course requires, the reports declare where LLMs were used (e.g. literature summaries, code scaffolding, writing).
