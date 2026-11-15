# RQ2 - answer from the saved results

Default setting (N = 10, T = 100, h = 10, class-weighted CE, normalisation fitted on the training stocks only), test days 9-10, scored on each test stock; values are means over the 5 test stocks and over seeds. Seeds - TransLOB: pooled 3, transfer 1, loso 3; DeepLOB: pooled 3, transfer 1, loso 3; CNN: pooled 3, transfer 1, loso 3; MLP: pooled 3, transfer 3, loso 3; CKS OFI + LR: pooled 1, transfer 1, loso 1. OFI + LR uses the CKS features.

## 1. Seen vs unseen stocks

| Model | Metric | Own stock only (seen) | One other stock (unseen) | Four others (unseen) | Four incl. it (seen) | All five (seen) |
|---|---|---|---|---|---|---|
| TransLOB | Macro-F1 (%) | 74.23 | 43.26 | 74.80 | 76.46 | 77.54 |
| TransLOB | MCC | 0.611 | 0.273 | 0.622 | 0.649 | 0.664 |
| TransLOB | Directional AUC | 0.935 | 0.804 | 0.940 | 0.947 | 0.952 |
| DeepLOB | Macro-F1 (%) | 35.83 | 23.48 | 58.62 | 66.82 | 67.85 |
| DeepLOB | MCC | 0.066 | 0.007 | 0.424 | 0.522 | 0.536 |
| DeepLOB | Directional AUC | 0.527 | 0.506 | 0.777 | 0.845 | 0.865 |
| CNN | Macro-F1 (%) | 33.15 | 24.28 | 58.17 | 66.23 | 68.09 |
| CNN | MCC | 0.028 | 0.009 | 0.425 | 0.516 | 0.537 |
| CNN | Directional AUC | 0.505 | 0.502 | 0.781 | 0.842 | 0.863 |
| MLP | Macro-F1 (%) | 44.59 | 25.42 | 40.03 | 46.82 | 47.83 |
| MLP | MCC | 0.176 | 0.033 | 0.196 | 0.241 | 0.253 |
| MLP | Directional AUC | 0.745 | 0.628 | 0.731 | 0.767 | 0.771 |
| CKS OFI + LR | Macro-F1 (%) | 71.66 | 66.92 | 67.39 | 69.26 | 68.98 |
| CKS OFI + LR | MCC | 0.571 | 0.506 | 0.510 | 0.534 | 0.530 |
| CKS OFI + LR | Directional AUC | 0.939 | 0.926 | 0.933 | 0.937 | 0.937 |
| Last-move baseline (no training) | Macro-F1 (%) | 78.09 | 78.09 | 78.09 | 78.09 | 78.09 |

## 2. The cost of an unseen stock (paired over the 5 test stocks)

- Macro-F1 (%), TransLOB: seen − unseen, 4 training stocks: +1.66 (range -2.24 to +4.86; > 0 on 4/5 stocks; Wilcoxon p = 0.312, paired t p = 0.258) - cost of never seeing the stock at equal training data (cleanest test).
- Macro-F1 (%), TransLOB: all five − other four: +2.75 (range -0.25 to +5.13; > 0 on 4/5 stocks; Wilcoxon p = 0.125, paired t p = 0.052) - cost of never seeing the stock (5 vs 4 training stocks).
- Macro-F1 (%), TransLOB: own stock − one other stock: +30.97 (range +17.03 to +50.10; > 0 on 5/5 stocks; Wilcoxon p = 0.062, paired t p = 0.004) - cost of never seeing the stock (1 training stock).
- Macro-F1 (%), TransLOB: other four − own stock only: +0.56 (range -4.44 to +12.84; > 0 on 1/5 stocks; Wilcoxon p = 0.625, paired t p = 0.867) - can four other stocks replace the stock's own data?.
- Macro-F1 (%), DeepLOB: seen − unseen, 4 training stocks: +8.19 (range +1.08 to +33.26; > 0 on 5/5 stocks; Wilcoxon p = 0.062, paired t p = 0.263) - cost of never seeing the stock at equal training data (cleanest test).
- Macro-F1 (%), DeepLOB: all five − other four: +9.23 (range +1.63 to +34.50; > 0 on 5/5 stocks; Wilcoxon p = 0.062, paired t p = 0.222) - cost of never seeing the stock (5 vs 4 training stocks).
- Macro-F1 (%), DeepLOB: own stock − one other stock: +12.34 (range +2.21 to +25.21; > 0 on 5/5 stocks; Wilcoxon p = 0.062, paired t p = 0.037) - cost of never seeing the stock (1 training stock).
- Macro-F1 (%), DeepLOB: other four − own stock only: +22.80 (range -12.96 to +39.20; > 0 on 4/5 stocks; Wilcoxon p = 0.188, paired t p = 0.097) - can four other stocks replace the stock's own data?.
- Macro-F1 (%), CNN: seen − unseen, 4 training stocks: +8.07 (range -0.40 to +34.36; > 0 on 4/5 stocks; Wilcoxon p = 0.188, paired t p = 0.291) - cost of never seeing the stock at equal training data (cleanest test).
- Macro-F1 (%), CNN: all five − other four: +9.93 (range +1.36 to +35.05; > 0 on 5/5 stocks; Wilcoxon p = 0.062, paired t p = 0.193) - cost of never seeing the stock (5 vs 4 training stocks).
- Macro-F1 (%), CNN: own stock − one other stock: +8.87 (range +3.54 to +15.32; > 0 on 5/5 stocks; Wilcoxon p = 0.062, paired t p = 0.011) - cost of never seeing the stock (1 training stock).
- Macro-F1 (%), CNN: other four − own stock only: +25.01 (range -5.50 to +41.42; > 0 on 4/5 stocks; Wilcoxon p = 0.125, paired t p = 0.052) - can four other stocks replace the stock's own data?.
- Macro-F1 (%), MLP: seen − unseen, 4 training stocks: +6.80 (range -1.29 to +28.16; > 0 on 3/5 stocks; Wilcoxon p = 0.312, paired t p = 0.283) - cost of never seeing the stock at equal training data (cleanest test).
- Macro-F1 (%), MLP: all five − other four: +7.80 (range +0.54 to +29.16; > 0 on 5/5 stocks; Wilcoxon p = 0.062, paired t p = 0.223) - cost of never seeing the stock (5 vs 4 training stocks).
- Macro-F1 (%), MLP: own stock − one other stock: +19.16 (range +14.18 to +24.73; > 0 on 5/5 stocks; Wilcoxon p = 0.062, paired t p = 0.001) - cost of never seeing the stock (1 training stock).
- Macro-F1 (%), MLP: other four − own stock only: -4.56 (range -22.61 to +5.24; > 0 on 3/5 stocks; Wilcoxon p = 0.812, paired t p = 0.457) - can four other stocks replace the stock's own data?.
- Macro-F1 (%), CKS OFI + LR: seen − unseen, 4 training stocks: +1.87 (range +0.30 to +6.09; > 0 on 5/5 stocks; Wilcoxon p = 0.062, paired t p = 0.155) - cost of never seeing the stock at equal training data (cleanest test).
- Macro-F1 (%), CKS OFI + LR: all five − other four: +1.59 (range +0.36 to +5.52; > 0 on 5/5 stocks; Wilcoxon p = 0.062, paired t p = 0.183) - cost of never seeing the stock (5 vs 4 training stocks).
- Macro-F1 (%), CKS OFI + LR: own stock − one other stock: +4.74 (range +2.29 to +10.49; > 0 on 5/5 stocks; Wilcoxon p = 0.062, paired t p = 0.031) - cost of never seeing the stock (1 training stock).
- Macro-F1 (%), CKS OFI + LR: other four − own stock only: -4.27 (range -9.85 to -0.78; > 0 on 0/5 stocks; Wilcoxon p = 0.062, paired t p = 0.048) - can four other stocks replace the stock's own data?.
- Macro-F1 (%), transfer cost TransLOB − CKS OFI + LR: -0.21 (range -2.54 to +2.91; > 0 on 2/5 stocks; Wilcoxon p = 0.812, paired t p = 0.829) - does TransLOB lose more than CKS OFI + LR on an unseen stock? (> 0 = yes).
- Macro-F1 (%), transfer cost DeepLOB − CKS OFI + LR: +6.32 (range -0.16 to +27.17; > 0 on 4/5 stocks; Wilcoxon p = 0.188, paired t p = 0.296) - does DeepLOB lose more than CKS OFI + LR on an unseen stock? (> 0 = yes).
- Macro-F1 (%), transfer cost CNN − CKS OFI + LR: +6.20 (range -0.70 to +28.27; > 0 on 2/5 stocks; Wilcoxon p = 0.812, paired t p = 0.330) - does CNN lose more than CKS OFI + LR on an unseen stock? (> 0 = yes).
- Macro-F1 (%), transfer cost MLP − CKS OFI + LR: +4.93 (range -2.52 to +22.07; > 0 on 3/5 stocks; Wilcoxon p = 0.312, paired t p = 0.334) - does MLP lose more than CKS OFI + LR on an unseen stock? (> 0 = yes).
- Macro-F1 (%), transfer cost TransLOB − CNN: -6.41 (range -29.50 to +0.72; > 0 on 1/5 stocks; Wilcoxon p = 0.188, paired t p = 0.331) - does TransLOB lose more than CNN on an unseen stock? (> 0 = yes).
- Macro-F1 (%), transfer cost DeepLOB − CNN: +0.13 (range -3.89 to +4.73; > 0 on 2/5 stocks; Wilcoxon p = 1.000, paired t p = 0.932) - does DeepLOB lose more than CNN on an unseen stock? (> 0 = yes).

- MCC, TransLOB: seen − unseen, 4 training stocks: +0.027 (range -0.022 to +0.076; > 0 on 4/5 stocks; Wilcoxon p = 0.312, paired t p = 0.192) - cost of never seeing the stock at equal training data (cleanest test).
- MCC, TransLOB: all five − other four: +0.042 (range +0.003 to +0.080; > 0 on 5/5 stocks; Wilcoxon p = 0.062, paired t p = 0.041) - cost of never seeing the stock (5 vs 4 training stocks).
- MCC, TransLOB: own stock − one other stock: +0.338 (range +0.119 to +0.571; > 0 on 5/5 stocks; Wilcoxon p = 0.062, paired t p = 0.009) - cost of never seeing the stock (1 training stock).
- MCC, TransLOB: other four − own stock only: +0.010 (range -0.068 to +0.194; > 0 on 1/5 stocks; Wilcoxon p = 0.625, paired t p = 0.837) - can four other stocks replace the stock's own data?.
- MCC, DeepLOB: seen − unseen, 4 training stocks: +0.097 (range +0.013 to +0.408; > 0 on 5/5 stocks; Wilcoxon p = 0.062, paired t p = 0.279) - cost of never seeing the stock at equal training data (cleanest test).
- MCC, DeepLOB: all five − other four: +0.112 (range +0.017 to +0.420; > 0 on 5/5 stocks; Wilcoxon p = 0.062, paired t p = 0.224) - cost of never seeing the stock (5 vs 4 training stocks).
- MCC, DeepLOB: own stock − one other stock: +0.059 (range +0.001 to +0.193; > 0 on 5/5 stocks; Wilcoxon p = 0.062, paired t p = 0.179) - cost of never seeing the stock (1 training stock).
- MCC, DeepLOB: other four − own stock only: +0.359 (range -0.116 to +0.594; > 0 on 4/5 stocks; Wilcoxon p = 0.125, paired t p = 0.060) - can four other stocks replace the stock's own data?.
- MCC, CNN: seen − unseen, 4 training stocks: +0.091 (range +0.003 to +0.378; > 0 on 5/5 stocks; Wilcoxon p = 0.062, paired t p = 0.277) - cost of never seeing the stock at equal training data (cleanest test).
- MCC, CNN: all five − other four: +0.112 (range +0.016 to +0.386; > 0 on 5/5 stocks; Wilcoxon p = 0.062, paired t p = 0.181) - cost of never seeing the stock (5 vs 4 training stocks).
- MCC, CNN: own stock − one other stock: +0.019 (range -0.008 to +0.052; > 0 on 3/5 stocks; Wilcoxon p = 0.312, paired t p = 0.170) - cost of never seeing the stock (1 training stock).
- MCC, CNN: other four − own stock only: +0.398 (range +0.067 to +0.601; > 0 on 5/5 stocks; Wilcoxon p = 0.062, paired t p = 0.020) - can four other stocks replace the stock's own data?.
- MCC, MLP: seen − unseen, 4 training stocks: +0.045 (range -0.011 to +0.154; > 0 on 3/5 stocks; Wilcoxon p = 0.312, paired t p = 0.206) - cost of never seeing the stock at equal training data (cleanest test).
- MCC, MLP: all five − other four: +0.057 (range +0.010 to +0.164; > 0 on 5/5 stocks; Wilcoxon p = 0.062, paired t p = 0.116) - cost of never seeing the stock (5 vs 4 training stocks).
- MCC, MLP: own stock − one other stock: +0.143 (range +0.091 to +0.213; > 0 on 5/5 stocks; Wilcoxon p = 0.062, paired t p = 0.003) - cost of never seeing the stock (1 training stock).
- MCC, MLP: other four − own stock only: +0.020 (range -0.054 to +0.075; > 0 on 3/5 stocks; Wilcoxon p = 0.312, paired t p = 0.488) - can four other stocks replace the stock's own data?.
- MCC, CKS OFI + LR: seen − unseen, 4 training stocks: +0.024 (range +0.005 to +0.068; > 0 on 5/5 stocks; Wilcoxon p = 0.062, paired t p = 0.098) - cost of never seeing the stock at equal training data (cleanest test).
- MCC, CKS OFI + LR: all five − other four: +0.020 (range +0.006 to +0.061; > 0 on 5/5 stocks; Wilcoxon p = 0.062, paired t p = 0.132) - cost of never seeing the stock (5 vs 4 training stocks).
- MCC, CKS OFI + LR: own stock − one other stock: +0.065 (range +0.039 to +0.117; > 0 on 5/5 stocks; Wilcoxon p = 0.062, paired t p = 0.009) - cost of never seeing the stock (1 training stock).
- MCC, CKS OFI + LR: other four − own stock only: -0.061 (range -0.112 to -0.012; > 0 on 0/5 stocks; Wilcoxon p = 0.062, paired t p = 0.020) - can four other stocks replace the stock's own data?.
- MCC, transfer cost TransLOB − CKS OFI + LR: +0.003 (range -0.027 to +0.039; > 0 on 3/5 stocks; Wilcoxon p = 1.000, paired t p = 0.802) - does TransLOB lose more than CKS OFI + LR on an unseen stock? (> 0 = yes).
- MCC, transfer cost DeepLOB − CKS OFI + LR: +0.073 (range -0.007 to +0.340; > 0 on 3/5 stocks; Wilcoxon p = 0.625, paired t p = 0.336) - does DeepLOB lose more than CKS OFI + LR on an unseen stock? (> 0 = yes).
- MCC, transfer cost CNN − CKS OFI + LR: +0.067 (range -0.009 to +0.310; > 0 on 2/5 stocks; Wilcoxon p = 0.812, paired t p = 0.338) - does CNN lose more than CKS OFI + LR on an unseen stock? (> 0 = yes).
- MCC, transfer cost MLP − CKS OFI + LR: +0.021 (range -0.031 to +0.086; > 0 on 3/5 stocks; Wilcoxon p = 0.438, paired t p = 0.387) - does MLP lose more than CKS OFI + LR on an unseen stock? (> 0 = yes).
- MCC, transfer cost TransLOB − CNN: -0.064 (range -0.302 to +0.011; > 0 on 2/5 stocks; Wilcoxon p = 0.438, paired t p = 0.347) - does TransLOB lose more than CNN on an unseen stock? (> 0 = yes).
- MCC, transfer cost DeepLOB − CNN: +0.006 (range -0.043 to +0.034; > 0 on 3/5 stocks; Wilcoxon p = 0.812, paired t p = 0.665) - does DeepLOB lose more than CNN on an unseen stock? (> 0 = yes).

- TransLOB keeps 98.0% of its seen-stock macro-F1 on an unseen stock at equal training data (worst: stock 5, 94.0%).
- DeepLOB keeps 86.8% of its seen-stock macro-F1 on an unseen stock at equal training data (worst: stock 5, 47.7%).
- CNN keeps 87.6% of its seen-stock macro-F1 on an unseen stock at equal training data (worst: stock 5, 45.4%).
  - Caution: CNN trained on a single stock did not learn (MCC 0.028 even on its own stock), so its single-stock rows (own / one other stock) say nothing about transfer.
- MLP keeps 84.2% of its seen-stock macro-F1 on an unseen stock at equal training data (worst: stock 5, 36.0%).
- CKS OFI + LR keeps 97.2% of its seen-stock macro-F1 on an unseen stock at equal training data (worst: stock 5, 90.4%).

Five test stocks allow at most p = 0.0625 (Wilcoxon); read the size, the stock wins and the range together. TransLOB / DeepLOB / CNN single-stock transfer runs are seed 0 only (their LOSO and pooled runs have 3 seeds). Full tables: rq2_conditions.csv, rq2_matrices.csv, rq2_tests.csv.
