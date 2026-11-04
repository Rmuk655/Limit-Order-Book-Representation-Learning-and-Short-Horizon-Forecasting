# FI-2010 dataset: a simple guide

FI-2010 is a benchmark for predicting whether a stock's **mid-price will go up, stay approximately unchanged, or go down** from recent limit order book information.

The original study covers five Helsinki stocks over 10 trading days, June 1-14, 2010: Kesko, Outokumpu, Sampo, Rautaruukki, and Wartsila. The data comes from NASDAQ Nordic. See the [original dataset paper, Section 3](https://arxiv.org/html/1705.03233#S3).

## 1. What is an order book?

An order book contains outstanding buy and sell orders:

- **Bid:** a price buyers offer, with the volume available at that price.
- **Ask:** a price sellers request, with the volume available at that price.
- **Level 1:** the highest bid and lowest ask. Deeper levels are less competitive prices.
- **Mid-price:** `(best ask price + best bid price) / 2`.

FI-2010 contains 10 levels on each side. The goal is a three-class direction prediction, rather than an exact future price. [DeepLOB, Section III](https://arxiv.org/html/1808.03668#S3) explains these concepts.

## 2. What did you download?

Your files are under:

```text
data/published/BenchmarkDatasets/BenchmarkDatasets/BenchmarkDatasets/
    Auction/
    NoAuction/
        1.NoAuction_Zscore/
        2.NoAuction_MinMax/
        3.NoAuction_DecPre/
```

`Auction` and `NoAuction` distinguish inclusion or exclusion of auction-period data. The updated CNN starts from **NoAuction + DecPre** and fits its own feature scaling on training days only.

The three scaling options are ZScore (subtract mean, divide by standard deviation), MinMax (scale by the minimum and range), and DecPre (divide by powers of ten). **DecPre is also normalized; its prices are not original euro prices.** These transformations are described in the [dataset paper, Equations 5-7](https://arxiv.org/html/1705.03233#S3).

## 3. How to read a text file

**Rows are variables; columns are observations.** The downloaded files have shape `(149, number_of_observations)`. Transpose them for the usual machine-learning layout.

| File rows, counting from 1 | Python slice | Contents |
|---|---|---|
| 1-40 | `a[:40]` | Prices and volumes at 10 book levels |
| 41-144 | `a[40:144]` | 104 supplied derived features |
| 145-149 | `a[144:149]` | Five movement labels, one per horizon |

The first 40 variables repeat this group for levels 1 through 10:

```text
ask_price, ask_volume, bid_price, bid_volume
```

The remaining features include spreads, mid-prices, price differences, volume summaries, and measures of activity. They are not another 104 book levels. See the [paper's feature table](https://arxiv.org/html/1705.03233#S3) and the [local layout audit](../results/data_audit.md).

Locally, `Train_Dst_NoAuction_ZScore_CF_1.txt` has shape **149 x 39,512**.

## 4. Labels, horizons, and history

| Label row, counting from 1 | Python row index | Horizon in sampled steps | Usual event-horizon name |
|---|---|---|---|
| 145 | 144 | 1 | 10 |
| 146 | 145 | 2 | 20 |
| 147 | 146 | 3 | 30 |
| 148 | 147 | 5 | 50 |
| 149 | 148 | 10 | 100 |

Each sampled step represents 10 underlying events. Event time is not seconds: market activity determines how much clock time passes. The [dataset paper](https://arxiv.org/html/1705.03233#S3) describes this sampling.

The released codes and this project's PyTorch indices are:

| Meaning | File code | After subtracting 1 |
|---|---|---|
| Up | 1 | 0 |
| Stationary | 2 | 1 |
| Down | 3 | 2 |

**History and horizon are different.** A history window of 100 uses 100 past sampled observations. Selecting the first label row chooses the 10-event horizon; it does not make the history window 10 observations long.

The paper describes thresholding a smoothed future mid-price change. However, the [local audit, Section 4](../results/data_audit.md) does not reproduce the released labels exactly from that formula and finds evidence of alignment overlap with the current observation. Keep released labels for benchmark reproduction; do not shift them just to improve scores.

## 5. What does `CF_1` mean?

`CF` identifies an anchored cross-validation fold. Training expands while testing moves to the following day. This is the [original evaluation protocol](https://arxiv.org/html/1705.03233#S3).

| Fold | Training file contains | Testing file contains |
|---|---|---|
| `CF_1` | Day 1 | Day 2 |
| `CF_2` | Days 1-2 | Day 3 |
| `CF_7` | Days 1-7 | Day 8 |
| `CF_9` | Days 1-9 | Day 10 |

**Training files overlap.** Do not concatenate `Train_CF_1` through `Train_CF_9`: that duplicates observations.

The [local audit](../results/data_audit.md) verifies that files are arranged by stock. A cumulative training file contains stock 1's days, then stock 2's days, and so on. Therefore, cutting off the last 20% of rows is not a split by trading day across all stocks.

## 6. Loading example

Run from the repository root:

```python
from pathlib import Path
import numpy as np

folder = Path(
    "data/published/BenchmarkDatasets/BenchmarkDatasets/BenchmarkDatasets/"
    "NoAuction/1.NoAuction_Zscore/NoAuction_Zscore_Training"
)
a = np.loadtxt(folder / "Train_Dst_NoAuction_ZScore_CF_1.txt",
               dtype=np.float32)

X_book = a[:40].T.copy()       # (39512, 40): book variables only
X_all = a[:144].T.copy()       # (39512, 144): all supplied features
y = a[144:149].T.astype(np.int64) - 1  # (39512, 5)
y_h10 = y[:, 0]                # first horizon; codes 0, 1, 2
```

This reads a file; it does not identify stock boundaries or construct training windows.

## 7. Rules for training in this project

- Split by whole days: **days 1-7 train, day 8 validation, days 9-10 test**. This is the project's chosen split, distinct from reporting all nine original folds.
- Keep each input window within one stock and one trading day. Fit any new scaling on training data only.
- Do not assume released normalization is fitted to your custom split. The local audit finds expanding historical scaling for released test days; see [normalization details](../results/data_audit.md).
- Report macro-F1 and a confusion matrix alongside accuracy. A majority-class predictor can achieve substantial accuracy while missing directional moves.

For the existing boundary-aware loader and preprocessing workflow, see [DATA.md](../docs/DATA.md). For the official download record, see [Fairdata/Etsin](https://etsin.fairdata.fi/dataset/73eb48d7-4dbc-4a10-a52a-da745b47a649). Online paper descriptions and local audit findings are linked separately above because they do not settle every detail of the released labels.
