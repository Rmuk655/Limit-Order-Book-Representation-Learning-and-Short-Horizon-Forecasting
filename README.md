# Limit-Order-Book Representation Learning and Short-Horizon Forecasting

This is Project 13 for AI4403 AI in Finance at IIT Hyderabad (2026). We convert limit-order-book (LOB) snapshots into tensors and
sequences and forecast short-horizon mid-price movement, spread and volatility. The focus is on **which
representations, LOB levels and horizons carry stable predictive information**, and whether that information
**transfers across instruments**.

Full plan: [docs/PLAN.md](docs/PLAN.md). Datasets, papers and code links: [resources.txt](resources.txt).

## Setup

```bash
pip install -r requirements.txt          # install the CUDA build of torch from pytorch.org if you have a GPU
python scripts/download_data.py          # all; or e.g. `fi2010 papers`. FI-2010 (~1 GB unzipped), LOBench panel (56 MB), LOBSTER samples (~0.6 GB), papers
python -m pytest -q tests                # sanity checks
```

## Run

```bash
python scripts/train.py --config configs/fi2010_deeplob.yaml
python scripts/train.py --config configs/fi2010_deeplob.yaml --set levels=5 window=50 horizon=50
python scripts/train.py --config configs/fi2010_deeplob.yaml --set model=lstm max_train_samples=20000 epochs=3
```

Each run writes `results/runs/<run>/metrics.json` (config, training curve, test metrics per day).

## Layout

```
src/lobrl/data.py       loaders (FI-2010, LOBSTER, LOBench), labels, purged splits, z-score, windowed dataset
src/lobrl/features.py   hand-crafted order-flow features (OFI, imbalance, micro-price) -- baseline
src/lobrl/models.py     DeepLOB (any number of levels), MLP, LSTM
scripts/                download_data.py, train.py
configs/                experiment configs (YAML)
tests/                  sanity checks
notebooks/              exploration and plots only (import from src/lobrl)
data/  results/  docs/  data is git-ignored; docs/PLAN.md has the full plan
```

## Conventions

- Snapshot columns per level: `[ask_price, ask_volume, bid_price, bid_volume]`.
- Labels: `0 = up, 1 = stationary, 2 = down`.
- Splits are always chronological, with a purge gap of `window + horizon`.

## Team

Krishnan, Karthikay, Adishesh

## LLM usage

As the course requires, the final report will declare where LLMs were used (e.g. literature summaries, code scaffolding, writing).
