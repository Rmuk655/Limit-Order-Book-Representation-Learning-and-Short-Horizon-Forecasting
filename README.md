# Limit-Order-Book Representation Learning and Short-Horizon Forecasting

This is Project 13 for AI4403 AI in Finance at IIT Hyderabad (2026). We convert limit-order-book (LOB) snapshots into tensors and
sequences and forecast short-horizon mid-price movement, spread and volatility. The focus is on **which
representations, LOB levels and horizons carry stable predictive information**, and whether that information
**transfers across instruments**.

- FI-2010 data pipeline: [docs/DATA.md](docs/DATA.md); data audit: [results/data_audit.md](results/data_audit.md)
- Papers: [docs/papers/](docs/papers/)
- Plan: [docs/PLAN.md](docs/PLAN.md)
- Datasets, papers and code links: [resources.txt](resources.txt)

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

Final report figures and extra analyses (no training; run from the repository root):

```bash
python analysis/rq1_analysis.py --root final_results/results --out final_results/rq1_results   # likewise rq2/rq3
python analysis/report_extra_figures.py      # copies/derives the report figures into docs/course/final_report/assets/
python scripts/compare_cnn_translob.py       # CNN vs TransLOB (paper settings) across horizons -> results/tables/cnn_vs_translob.*
python scripts/ensemble_cnn_translob.py      # CNN + TransLOB probability ensemble -> results/tables/ensemble_cnn_translob.*
```

The model architecture diagrams in the report are TikZ sources in
`docs/course/final_report/architecture_diagrams/` (compile each `arch_*.tex` with pdflatex; outputs go to `assets/`).

## Layout

Follows the course handbook's suggested repository standard (Appendix A).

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
                             course/: final report (report.pdf, final_report/), midterm report, slides (presentation/)
final_results/               final metrics and RQ1-RQ3 figures/tables
```

## Conventions

- Snapshot columns per level: `[ask_price, ask_volume, bid_price, bid_volume]`.
- Labels: `0 = up, 1 = stationary, 2 = down`.
- FI-2010 split (midterm): days 1-7 train, day 8 validation, days 9 and 10 test. Normalisation uses training days only,
  and a window never crosses a (stock, day) boundary. See [docs/DATA.md](docs/DATA.md).

## Team

Krishnan, Karthikay, Adishesh

## LLM usage

As the course requires, the reports declare where LLMs were used (e.g. literature summaries, code scaffolding, writing).
