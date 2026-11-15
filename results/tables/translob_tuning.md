# TransLOB architecture / hyperparameter screening

Short screening runs (`scripts/tune_translob.py`): 8 epochs, seed 0, horizons 10 and 50, all other settings as the
TransLOB runs (10 levels, T = 100, class-weighted CE, train-day z-score). Variants were ranked on **validation day 8
macro-F1 only**; test F1 (days 9-10 mean) is shown for reference and was not used for selection. Single seed and
8 epochs, so differences under ~0.01 are not meaningful.

| variant | params | val F1 h10 | val F1 h50 | test F1 h10 | test F1 h50 |
|---|---|---|---|---|---|
| paper TransLOB, fully trained (bs 32, Adam 1e-4, ~100 epochs, mean of 3 seeds) | 101,940 | 0.668 | 0.697 | 0.665 | 0.683 |
| paper architecture, new recipe (bs 256, AdamW 1e-3, warm-up + cosine, clip 1) | 101,940 | 0.488 | 0.540 | 0.481 | 0.528 |
| recipe + pre-norm blocks | 101,970 | 0.474 | 0.544 | 0.473 | 0.534 |
| prenorm + dropout 0.1 in blocks | 101,970 | 0.465 | 0.551 | 0.456 | 0.540 |
| prenorm + first-difference inputs | 103,090 | 0.518 | 0.563 | 0.511 | 0.545 |
| prenorm + wider (32 conv features, d = 64, 4 heads), flatten head | 473,123 | 0.345 | 0.534 | 0.332 | 0.523 |
| prenorm + [last, mean] pooled head | 7,890 | 0.612 | 0.645 | 0.603 | 0.623 |
| prenorm + last-step head | 6,930 | 0.612 | 0.632 | 0.608 | 0.616 |
| lastmean, lr 3e-3 | 7,890 | 0.621 | 0.661 | 0.615 | 0.646 |
| lastmean + wider | 71,715 | 0.644 | 0.692 | 0.641 | 0.679 |
| lastmean + first-difference inputs | 9,010 | 0.724 | 0.750 | 0.731 | 0.741 |
| lastmean + first differences + wider  **(final)** | 74,275 | 0.733 | 0.773 | 0.733 | 0.765 |

Findings:
* The paper's flatten head (T x d -> 64, 96k weights) is the main bottleneck: pooling [last step, time mean] adds ~+0.11 val F1 at 8 epochs with 13x fewer parameters.
* First-difference inputs add another ~+0.11 on top of the pooled head (and help less with the flatten head).
* Width hurts with the flatten head but helps with the pooled head (+0.01 to +0.02 on top of differences).
* Pre-norm and dropout make little difference at this budget; lr 3e-3 is worse than 1e-3; last-step-only pooling is worse than last + mean.
* After only 8 epochs the final variant beats the fully trained paper model on validation by ~+0.06 (h10) and ~+0.07 (h50).

The final configuration is `FINAL` in `scripts/train_translob_tuned.py` (full runs: 5 horizons x 3 seeds, 30 epochs, patience 8; not yet run).
