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

## 5. Timeline (today is 1 Oct 2026)

| When | Milestone |
|---|---|
| **by 5 Oct** | Email TAs the team number, project number (13) and preferred meeting window (one person sends it) |
| **5–7 Oct** | Midterm write-up: literature survey (3 pp), problem statement (1 pp), investigation plan (2 pp), outcomes and work allocation. Email it to Prof. Ghalme, CC Vishnu and Kush, **one sender**. The handbook deadline was end-September, so send ASAP |
| 9/10 Oct | Progress meeting (C-706, MAE). Bring E1 numbers on FI-2010 |
| 11–20 Oct | E1–E3 (baselines, level and history ablations) |
| 21–31 Oct | E4–E5 (normalisation and label robustness), R5 self-supervised encoder |
| 1–10 Nov | E6 transfer, E7 interpretability, E8 other targets |
| mid-Nov | Final ~8-page report, presentation/demo, cleaned repo with reproduction instructions |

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
