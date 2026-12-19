# Limit-Order-Book Representation Learning and Short-Horizon Forecasting

This is a team research project (IIT Hyderabad, 2026). We convert limit-order-book (LOB) snapshots into tensors and
sequences and forecast short-horizon mid-price movement, spread and volatility. The focus is on **which
representations, LOB levels and horizons carry stable predictive information**, and whether that information
**transfers across instruments**.

- FI-2010 data pipeline: [docs/DATA.md](docs/DATA.md); data audit: [results/data_audit.md](results/data_audit.md)
- Headline result: at h=50, tuned TransLOB reaches 86.4% macro-F1 (0.8643 ± 0.0015, 3 seeds) against 46.2% for the last-move rule and 74.3% for DeepLOB (row 27 of [final_results/results/translob_results/summary.csv](final_results/results/translob_results/summary.csv)). At h=10 it ties the last-move rule (79.3% against 79.5%, row 13), because at short horizons the label partly encodes the last input step. Full table in [docs/reports/final_report/body.tex](docs/reports/final_report/body.tex)
- Papers: links in [resources.txt](resources.txt) (section 2); `python scripts/download_data.py papers` downloads the arXiv ones
- Reports and slides are kept locally (not in the repository); the LaTeX sources are in [docs/reports/](docs/reports/)
- Plan: [docs/PLAN.md](docs/PLAN.md)
- Datasets, papers and code links: [resources.txt](resources.txt)

## Results

Test macro-F1 on FI-2010 days 9-10 (10 LOB levels, 100-snapshot window; learned models are the mean of 3 seeds). All rows are this project's own runs; "TransLOB (paper settings)" is our run of the published configuration. Source: Table `tab:main` in [docs/reports/final_report/body.tex](docs/reports/final_report/body.tex); tuned TransLOB rows also in [final_results/results/translob_results/summary.csv](final_results/results/translob_results/summary.csv).

| Model | h=10 | h=20 | h=30 | h=50 | h=100 |
|---|---|---|---|---|---|
| Last-move rule | 0.795 | 0.684 | 0.572 | 0.465 | 0.355 |
| OFI + logistic regression, short windows | 0.694 | 0.628 | 0.691 | 0.704 | 0.726 |
| MLP | 0.529 | 0.469 | 0.504 | 0.553 | 0.587 |
| CNN | 0.698 | 0.621 | 0.689 | 0.744 | 0.746 |
| DeepLOB | 0.704 | 0.621 | 0.693 | 0.743 | 0.745 |
| TransLOB (paper settings) | 0.666 | 0.599 | 0.648 | 0.685 | 0.676 |
| **TransLOB, tuned** | **0.793** | **0.684** | **0.791** | **0.864** | **0.820** |

Bold = best learned model. h is the prediction horizon in events. The last-move rule is strong at h=10 and h=20 because at short horizons the label partly encodes the last input step; from h=30 on, the tuned TransLOB leads every baseline.

```mermaid
flowchart LR
    R[FI-2010 raw files,<br/>one per day] --> S[split by day:<br/>1-7 train, 8 validation, 9-10 test]
    S --> N[z-score fitted on training days only]
    N --> W["windows that never cross a stock-day boundary;<br/>up / stationary / down labels at horizon h"]
    W --> M[models: last-move, OFI+LR, MLP, CNN,<br/>DeepLOB, TransLOB]
    M --> E["test macro-F1, MCC, per-class recall;<br/>3 seeds, leave-one-stock-out, LOBSTER transfer"]
```

## Setup

```bash
pip install -e ".[dev]"                  # installs the lobrl package + dependencies; use the CUDA build of torch from pytorch.org for a GPU
python scripts/download_data.py          # all; or e.g. `fi2010 papers`. FI-2010 (~1 GB unzipped), LOBench panel (56 MB), LOBSTER samples (~0.6 GB), papers
python scripts/download_data.py fi2010_full   # official FI-2010 release, one file per day (needed for the pipeline below)
python scripts/prepare_fi2010.py         # -> data/processed/fi2010.npz
python -m pytest                         # sanity checks
```

`requirements.txt` lists the same dependencies for `pip install -r requirements.txt`.

## Reproduce

```bash
python scripts/audit_fi2010.py           # layout, sanity, normalisation and label checks -> results/data_audit.md
python scripts/baselines.py              # majority + OFI logistic regression -> results/tables/baselines.json
bash scripts/run_e1.sh                   # preliminary queue: baselines, DeepLOB/LSTM/MLP, level ablation (~5 h on an RTX 4050)
python scripts/train.py --config configs/fi2010_deeplob.yaml --set levels=5 window=50 horizon=50
```

Each training run writes `results/runs/<run>/metrics.json` (config, training curve, test metrics per day).

Multi-seed reruns (DeepLOB, leave-one-stock-out, LOBSTER transfer, RQ3 sweeps) are launched with `run_seeds.sh` and
`run_seeds_extra.sh` and aggregated into mean ± std tables with `python scripts/aggregate_seeds.py`
(output: `results/tables/seed_aggregate/`, see [results/README.md](results/README.md)).

## Layout

Standard research-repository layout.

```
README.md                    problem, setup, data instructions, headline results
pyproject.toml, requirements.txt
configs/                     experiment configuration files (YAML)
src/lobrl/                   reusable package (the benchmark artifact)
  data.py                    loaders (FI-2010, LOBSTER, LOBench), leakage-safe FI-2010 pipeline (get_fi2010), labels, z-score, windows
  features.py                hand-crafted order-flow features (OFI, imbalance, micro-price)
  models.py                  DeepLOB (any number of levels), MLP, LSTM
  metrics.py                 accuracy, macro P/R/F1, MCC, per-class recall, confusion matrix
models/                      standalone model scripts: cnn.py, deepLOB.py, transLOB.py, mlp.py, ofi.py (run from repo root)
analysis/                    RQ1-RQ3 analysis and grid aggregation (run from repo root)
run_*.py, run_seeds*.sh      RQ3 / class-balance / grid experiment runners
scripts/                     download, baselines, train/evaluate, experiment queues
notebooks/                   exploratory analysis only
tests/                       sanity checks for transformations and financial identities
data/README.md               source, license, download/preparation instructions (data itself is git-ignored)
results/                     machine-readable metrics and lightweight final figures/tables
docs/                        plan, data pipeline (DATA.md), reference papers, architecture diagram;
                             reports/: final report (final_report/), slides (presentation/); built PDFs and slides are kept locally
final_results/               final metrics and RQ1-RQ3 figures/tables
```

## Conventions

- Snapshot columns per level: `[ask_price, ask_volume, bid_price, bid_volume]`.
- Labels: `0 = up, 1 = stationary, 2 = down`.
- FI-2010 split: days 1-7 train, day 8 validation, days 9 and 10 test. Normalisation uses training days only,
  and a window never crosses a (stock, day) boundary. See [docs/DATA.md](docs/DATA.md).

## Team

- **Krishnan:** FI-2010 data pipeline (leakage-safe split, training-only normalisation, labels, windows), DeepLOB experiments (66-run sensitivity grid, leave-one-stock-out, per-stock normalisation), multi-seed and LOBSTER transfer runs, Captum attributions, RQ3 label-composition and threshold study, tuned TransLOB runs, analysis scripts, report.
- **Adishesh:** CNN model and lookback/horizon grid, TransLOB model and attention-map analysis.
- **Karthikay:** MLP and order-flow (OFI) baselines.
