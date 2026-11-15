# RQ3 - answer from the saved results

One model on all five stocks, N = 10, T = 100; one factor changed at a time around h = 10, class-weighted CE, train-only normalisation. Test days 9-10. TransLOB / DeepLOB / CNN: 3 seeds for the horizons, seed 0 for the imbalance and normalisation runs; MLP: 3 seeds everywhere; OFI (CKS features): deterministic.

## 1. Label horizon

| h | TransLOB F1 / MCC | DeepLOB F1 / MCC | CNN F1 / MCC | MLP F1 / MCC | CKS OFI + LR F1 / MCC | Last-move F1 / MCC | Stationary share |
|---|---|---|---|---|---|---|---|
| 10 | 79.29 / 0.689 | 70.49 / 0.577 | 70.23 / 0.573 | 52.89 / 0.297 | 69.37 / 0.530 | 79.54 / 0.716 | 69% |
| 20 | 68.43 / 0.530 | 61.85 / 0.449 | 61.82 / 0.450 | 46.91 / 0.207 | 62.81 / 0.430 | 68.41 / 0.583 | 60% |
| 30 | 79.10 / 0.685 | 69.11 / 0.552 | 69.21 / 0.553 | 50.39 / 0.257 | 69.14 / 0.520 | 57.17 / 0.455 | 54% |
| 50 | 86.43 / 0.794 | 73.82 / 0.619 | 73.88 / 0.620 | 55.30 / 0.326 | 70.43 / 0.546 | 46.47 / 0.332 | 45% |
| 100 | 81.98 / 0.730 | 74.09 / 0.613 | 74.42 / 0.619 | 58.71 / 0.382 | 72.61 / 0.595 | 35.44 / 0.210 | 32% |

## 2. Class imbalance (plain CE − class-weighted CE, h = 10)

- TransLOB: Macro-F1 (%) -0.03; MCC +0.010; Accuracy (%) +1.59; Directional AUC -0.001; recall up / stationary / down -14.2 / +8.4 / -13.2 (seeds: 1).
- DeepLOB: Macro-F1 (%) +1.03; MCC +0.020; Accuracy (%) +2.82; Directional AUC +0.011; recall up / stationary / down -8.8 / +8.4 / -10.6 (seeds: 1).
- CNN: Macro-F1 (%) -0.63; MCC +0.003; Accuracy (%) +2.33; Directional AUC -0.017; recall up / stationary / down -11.9 / +9.1 / -13.6 (seeds: 1).
- MLP: Macro-F1 (%) -0.52; MCC +0.032; Accuracy (%) +6.70; Directional AUC +0.004; recall up / stationary / down -16.6 / +16.0 / -11.5 (seeds: 3).
- CKS OFI + LR: Macro-F1 (%) +0.15; MCC +0.025; Accuracy (%) +4.87; Directional AUC -0.001; recall up / stationary / down -20.9 / +16.2 / -20.0 (seeds: 1).

## 3. Normalisation (change from each model's default, h = 10)

- TransLOB, no normalisation: macro-F1 +0.20 (4/5 stocks up), MCC +0.002, directional AUC -0.001.
- TransLOB, released min-max: macro-F1 +0.24 (4/5 stocks up), MCC +0.003, directional AUC +0.002.
- TransLOB, released z-score: macro-F1 -0.30 (0/5 stocks up), MCC -0.005, directional AUC -0.001.
- TransLOB, one global z-score: macro-F1 +0.17 (4/5 stocks up), MCC +0.002, directional AUC +0.000.
- DeepLOB, no normalisation: macro-F1 -0.15 (3/5 stocks up), MCC -0.002, directional AUC -0.001.
- DeepLOB, released min-max: macro-F1 -1.47 (0/5 stocks up), MCC -0.016, directional AUC -0.019.
- DeepLOB, released z-score: macro-F1 +1.08 (5/5 stocks up), MCC +0.014, directional AUC +0.014.
- DeepLOB, one global z-score: macro-F1 +0.32 (3/5 stocks up), MCC +0.003, directional AUC +0.007.
- CNN, no normalisation: macro-F1 +0.44 (2/5 stocks up), MCC +0.003, directional AUC +0.016.
- CNN, released min-max: macro-F1 -1.11 (0/5 stocks up), MCC -0.013, directional AUC -0.008.
- CNN, released z-score: macro-F1 +0.67 (4/5 stocks up), MCC +0.009, directional AUC +0.006.
- CNN, one global z-score: macro-F1 +0.09 (2/5 stocks up), MCC -0.001, directional AUC -0.004.
- MLP, released z-score: macro-F1 +0.14 (4/5 stocks up), MCC +0.001, directional AUC +0.004.
- CKS OFI + LR, raw OFI (no depth scaling): macro-F1 -2.45 (1/5 stocks up), MCC -0.042, directional AUC -0.010.

## 4. Are the RQ1 conclusions robust?

Sign of each gap at the default setting, and in how many of the other settings it is the same:

- Macro-F1 (%), TransLOB − CKS OFI + LR: +9.92 at the default; same sign in 10/10 other settings.
- Macro-F1 (%), DeepLOB − CKS OFI + LR: +1.12 at the default; same sign in 7/10 other settings (flips: h = 20, h = 30, Released min-max (neural only)).
- Macro-F1 (%), CNN − CKS OFI + LR: +0.86 at the default; same sign in 7/10 other settings (flips: h = 20, Plain CE (unweighted), Released min-max (neural only)).
- Macro-F1 (%), TransLOB − DeepLOB: +8.80 at the default; same sign in 10/10 other settings.
- Macro-F1 (%), TransLOB − CNN: +9.06 at the default; same sign in 10/10 other settings.
- Macro-F1 (%), DeepLOB − CNN: +0.26 at the default; same sign in 5/10 other settings (flips: h = 30, h = 50, h = 100, Released min-max (neural only), No normalisation (neural only)).
- Macro-F1 (%), CNN − MLP: +17.34 at the default; same sign in 10/10 other settings.
- Macro-F1 (%), MLP − CKS OFI + LR: -16.48 at the default; same sign in 10/10 other settings.
- Macro-F1 (%), TransLOB − Last-move baseline: -0.25 at the default; same sign in 4/10 other settings (flips: h = 20, h = 30, h = 50, h = 100, Released min-max (neural only), No normalisation (neural only)).
- Macro-F1 (%), DeepLOB − Last-move baseline: -9.04 at the default; same sign in 7/10 other settings (flips: h = 30, h = 50, h = 100).
- Macro-F1 (%), CNN − Last-move baseline: -9.31 at the default; same sign in 7/10 other settings (flips: h = 30, h = 50, h = 100).
- Macro-F1 (%), CKS OFI + LR − Last-move baseline: -10.17 at the default; same sign in 7/10 other settings (flips: h = 30, h = 50, h = 100).

- MCC, TransLOB − CKS OFI + LR: +0.159 at the default; same sign in 10/10 other settings.
- MCC, DeepLOB − CKS OFI + LR: +0.047 at the default; same sign in 10/10 other settings.
- MCC, CNN − CKS OFI + LR: +0.043 at the default; same sign in 10/10 other settings.
- MCC, TransLOB − DeepLOB: +0.112 at the default; same sign in 10/10 other settings.
- MCC, TransLOB − CNN: +0.116 at the default; same sign in 10/10 other settings.
- MCC, DeepLOB − CNN: +0.004 at the default; same sign in 5/10 other settings (flips: h = 20, h = 30, h = 50, h = 100, No normalisation (neural only)).
- MCC, CNN − MLP: +0.277 at the default; same sign in 10/10 other settings.
- MCC, MLP − CKS OFI + LR: -0.233 at the default; same sign in 10/10 other settings.
- MCC, TransLOB − Last-move baseline: -0.027 at the default; same sign in 7/10 other settings (flips: h = 30, h = 50, h = 100).
- MCC, DeepLOB − Last-move baseline: -0.139 at the default; same sign in 7/10 other settings (flips: h = 30, h = 50, h = 100).
- MCC, CNN − Last-move baseline: -0.143 at the default; same sign in 7/10 other settings (flips: h = 30, h = 50, h = 100).
- MCC, CKS OFI + LR − Last-move baseline: -0.186 at the default; same sign in 7/10 other settings (flips: h = 30, h = 50, h = 100).

Full tables: rq3_effects.csv (each setting vs the default, all metrics, per-stock counts and Wilcoxon p), rq3_robustness.csv (every conclusion under every setting).
