# Project Plan: LOB Representation Learning & Short-Horizon Forecasting

AI4403 AI in Finance, IIT Hyderabad, 2026. Project 13. Team: Krishnan, Karthikay, Adishesh.
The project is worth 25/100 of the course grade.

## 1. Problem (from the handbook)

Convert limit-order-book (LOB) snapshots into structured tensors or sequences and forecast short-horizon
**mid-price movement, spread or volatility**. The grade rewards the *study* of **representation, horizon,
generalisation and interpretability**, not leaderboard accuracy.

**Formulation.** Mid-price $m_t = (a_t^{(1)} + b_t^{(1)})/2$. Direction label at horizon $h$:

$$y_t = \operatorname{sign}(m_{t+h} - m_t) \in \{-1, 0, +1\}$$

The neutral band $|r_t| \le \alpha$ maps to 0. Smoothed variants (FI-2010, DeepLOB) replace $m_{t+h}$ with the mean of
the next $h$ mid-prices. Given the window $X_{t-T+1:t} \in \mathbb{R}^{T \times 4L}$ ($T$ snapshots, $L$ levels,
[ask_p, ask_v, bid_p, bid_v] per level), train $p_\theta(y \mid X)$ with class-weighted cross-entropy:

$$\mathcal{L}(\theta) = -\sum_t \sum_k w_k\, \mathbb{1}\{y_t = k\} \log p_\theta(k \mid X_t), \qquad w_k = \frac{N}{K n_k}$$

We compare the learned representation against **hand-crafted order-flow-imbalance (OFI)** features.

**Research questions (handbook):**

1. **RQ1 (levels and history):** Which LOB levels $L$ and history lengths $T$ materially contribute to predictive performance?
2. **RQ2 (transfer):** Do learned representations transfer across instruments, or do they only memorise instrument-specific microstructure?
3. **RQ3 (robustness):** How robust are the conclusions to the choice of normalisation, label horizon/threshold and class-imbalance handling?

**Required artifact:** a leakage-safe, reproducible LOB forecasting benchmark, plus an analysis of which representations,
levels and horizons hold stable predictive information. The `src/lobrl` package is that artifact.

## 2. Data

| Dataset | Use | Status |
|---|---|---|
| FI-2010 (NoAuction, DecPre), 5 stocks × 10 days | Main benchmark, comparable with the literature, RQ1 and RQ3 | downloaded |
| LOBench 50-stock SZSE panel (de-identified) | RQ2: train on N stocks, test on unseen stocks | downloaded |
| LOBSTER samples (AAPL, AMZN, GOOG, INTC, MSFT, 1 day, 10 levels) | Cross-market OOD test; raw events enable true OFI and our own labels | downloaded |
| Full FI-2010, LOBench CSVs, 31 GB set | Not used (too large for a laptop) | links in `resources.txt` |

### Known pitfalls to document

1. **FI-2010 labels are smoothed.** Accuracy on them overstates tradeable signal. Re-label with the "point" definition too.
2. **Random shuffling of overlapping windows leaks future data.** Use chronological splits with a purge gap of $T + h$ (see `splits.py`).
3. **Feature-wise z-score breaks the price ordering across levels** (LOBench §3.2.3). Compare it with a global z-score.
4. **The stationary class dominates at short horizons.** Report macro-F1 and MCC, not just accuracy.

## 3. Methodology

### 3.1 Representations (the core comparison)

| ID | Representation | Model(s) |
|---|---|---|
| R0 | Hand-crafted: multi-level OFI (rolling), volume imbalance, micro-price, spread | Logistic regression, gradient boosting |
| R1 | Raw window $T \times 4L$, flattened | MLP |
| R2 | Raw window as a sequence | LSTM |
| R3 | Raw window as an "image" (level × time) | DeepLOB (CNN + Inception + LSTM) |
| R4 | Patch / attention representation | TransLOB or a light LiT-style transformer (stretch) |
| R5 | Self-supervised encoder (masked reconstruction, à la LOBench), then a frozen linear probe | probe on direction / spread / volatility |

The last three tasks (direction, spread, volatility) all use the same frozen encoder. This tests whether the
representation is *general* or tied to one task, which is the LOBench argument.

### 3.2 Experiments

| Exp | Question | Design |
|---|---|---|
| E1 | Baselines | Majority class, R0 logistic/GBM, MLP, LSTM, DeepLOB on FI-2010, $h \in \{10, 20, 50, 100\}$ |
| E2 | RQ1: levels | $L \in \{1, 2, 5, 10\}$ (DeepLOB is generalised to any $L$) |
| E3 | RQ1: history | $T \in \{10, 20, 50, 100\}$ |
| E4 | RQ3: normalisation | feature-wise z-score vs. global z-score vs. DecPre (LOBSTER and FI-2010) |
| E5 | RQ3: labels | point vs. smoothed labels; threshold $\alpha$; weighted vs. unweighted loss |
| E6 | RQ2: transfer | LOBench: train on 40 assets, test on 10 unseen (zero-shot, then linear-probe, then fine-tune). LOBSTER: leave-one-stock-out. FI-2010 → LOBSTER cross-market |
| E7 | Interpretability | Integrated Gradients (Captum) over the level × time grid; permutation importance per level; correlation of learned features with OFI |
| E8 | Other targets | Spread and realised volatility at horizon $h$ (regression) with the same encoders |

Reruns use 3-4 seeds (DeepLOB Setup 2 and leave-one-stock-out: 4; LOBSTER transfer: 3; RQ3 sweeps: 4) and report mean ± std. Each split is chronological and purged.

### 3.3 Metrics

- Classification: macro-F1 (headline), MCC, Cohen's κ, per-class precision/recall, confusion matrix.
- Regression: MSE, MAE and $R^2$ against a persistence baseline.
- A small economic sanity check: a naive signal-following P&L before and after a half-spread cost. This shows whether the
  "accuracy" survives frictions.

## 4. Repository and current state

The code is deliberately small (~450 lines). It is a starting point, not a framework.

- `src/lobrl/data.py`: loaders for FI-2010, LOBSTER and LOBench; three label schemes; purged chronological split; feature-wise and global z-score; windowed dataset.
- `src/lobrl/features.py`: OFI, volume imbalance and micro-price (baseline R0).
- `src/lobrl/models.py`: DeepLOB (any $L$), MLP and LSTM, each with `encode()` to expose the representation.
- `scripts/train.py` and `configs/fi2010_deeplob.yaml`: an end-to-end FI-2010 run with metrics saved to `results/runs/`.
- `tests/test_basic.py`: sanity checks. All pass.
- `run_grid.py`, `aggregate_grid.py`, `scripts/build_grid_tables.py`: DeepLOB sensitivity grid (66 runs, 3 seeds); tables in `results/grid_summary.csv`.
- `deeplob_captum_bundle/`: Setup 2 reproduction, leave-one-stock-out (`run_loso.py`, `run_loso_norm.py`, `loso_diagnose.py`), LOBSTER transfer, Captum code and `captum_visualizations/`.
- `run_rq3_*.py`, `run_class_balance_sensitivity.py`, `scripts/experiment_rq3_labels.py`: RQ3 sweeps (label shift, threshold, horizon, class balance).
- `cnn_rq1_results/`, `cnn_results_all_stocks/`: CNN RQ1 sweep on the 5 FI-2010 stocks (h=10; levels L=1,2,5,10 at T=100; history T=1,10,20,50,100 at L=10; standard vs weighted CE; seed 42 only).

## 5. Status (updated 10 Nov 2026)

| Item | Status | Note |
|---|---|---|
| E1 baselines, DeepLOB on FI-2010 | Done | |
| E2/E3 levels and history (DeepLOB grid) | Done | 66 runs, 3 seeds, mean ± std |
| E2/E3 levels and history (CNN) | Done, 1 seed | Gain saturates at L=5; T=1 is near chance, T=10 captures nearly all signal. Multi-seed pending |
| E4/E5 normalisation, labels, class balance (RQ3) | Done | Weighted CE lowers accuracy and does not raise macro-F1 |
| E6 transfer: leave-one-stock-out | Done | Folds 0 and 4 collapse under the original normalisation; diagnosed, per-stock-normalised rerun added |
| E6 transfer: LOBSTER | Done | Combined, calibrated and pairwise variants |
| E7 interpretability (Captum) | Code and output folder present | Check figures against the report |
| CNN single-stock training (`cnn_experiments`, e5/e6b/e7) | Done | Backed up in `results/server_backup_2026-11-10/` |
| Final ~8-page report | Not in repo | Deadline 22 Nov 2026 |
| Presentation | Not started in repo | Deadline 22 Nov 2026 |
| LLM-use declaration | To write | Required by the course |
| IITH server backup | Done 8 and 10 Nov | Account deleted 20 Nov 2026 |

## 5a. Timeline

| When | Milestone |
|---|---|
| Done | Midterm write-up and report, progress meeting, E1–E7 experiments |
| by 15 Nov | CNN multi-seed runs, CNN vs DeepLOB comparison at matched horizon, final tables and figures |
| by 18 Nov | Final backup of everything still on the server (before 20 Nov account deletion) |
| 22 Nov | Final ~8-page report, presentation, cleaned repo with reproduction instructions |

## 6. Work allocation (proposal, to agree as a team)

Everyone must understand the whole pipeline (the handbook requires it), but each person owns one area:

| Member | Owns |
|---|---|
| Krishnan | Data pipeline and benchmark artifact: loaders, labels, purged splits, normalisation (E4, E5), data-loading efficiency |
| Karthikay | Models: DeepLOB, LSTM/MLP, TransLOB/LiT-lite, self-supervised encoder (E1–E3, R4, R5) |
| Adishesh | Evaluation and analysis: transfer experiments (E6), interpretability (E7), spread/volatility targets (E8), economic sanity check |

Shared work: literature survey, report writing and the presentation.

## 7. Risks

| Risk | Mitigation |
|---|---|
| LOB direction signal is weak, so accuracy may disappoint | The handbook prioritises analysis over accuracy; frame the results around RQ1–3 |
| Laptop compute | FI-2010 plus samples are under 2 GB. Use `max_train_samples` for quick runs and the GPU for full runs |
| Stock identity is not given in the FI-2010 files | Use LOBench (50 assets) and LOBSTER (5 tickers) for per-instrument transfer |
| The LOBench panel is a "preview" release | Pin the download date and record checksums (`manifest.json`, `checksums.sha256`) |

## 8. LLM-use declaration

The course requires us to declare LLM usage in the report. Log it as we go (literature summaries, code scaffolding,
writing) so the final declaration is accurate.
