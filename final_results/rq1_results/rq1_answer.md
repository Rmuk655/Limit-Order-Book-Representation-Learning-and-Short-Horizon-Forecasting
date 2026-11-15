# RQ1 - answer from the saved results

Setting: one model on all five stocks, test days 9-10, h = 10 events, class-weighted CE, train-only normalisation. Mean ± std over seeds (TransLOB, DeepLOB, CNN and MLP: 3 seeds; OFI: deterministic).

## 1. Learned representation vs hand-crafted OFI

| Model | Macro-F1 (%) | MCC | Accuracy (%) | ROC-AUC | Directional AUC |
|---|---|---|---|---|---|
| TransLOB | 79.29 ± 0.20 | 0.689 ± 0.003 | 84.92 ± 0.19 | 0.917 ± 0.002 | 0.955 ± 0.001 |
| DeepLOB | 70.49 ± 0.39 | 0.577 ± 0.005 | 79.22 ± 0.15 | 0.879 ± 0.001 | 0.878 ± 0.005 |
| CNN | 70.23 ± 0.55 | 0.573 ± 0.007 | 78.93 ± 0.41 | 0.876 ± 0.004 | 0.877 ± 0.008 |
| MLP | 52.89 ± 1.01 | 0.297 ± 0.014 | 66.05 ± 1.26 | 0.714 ± 0.006 | 0.775 ± 0.009 |
| CKS+OBI + LR | 72.50 | 0.576 | 79.38 | 0.855 | 0.943 |
| CKS OFI + LR | 69.37 | 0.530 | 75.85 | 0.845 | 0.940 |
| OBI + LR | 44.46 | 0.223 | 48.67 | 0.682 | 0.767 |
| Last-move baseline | 79.54 | 0.716 | 87.07 | – | – |

- CNN vs the best OFI model (CKS+OBI + LR): Macro-F1 (%) -2.27 (better on 2/5 stocks, Wilcoxon p = 0.62); MCC -0.002 (better on 3/5 stocks, Wilcoxon p = 1.00); Directional AUC -0.066 (better on 0/5 stocks, Wilcoxon p = 0.06); ROC-AUC (OvR) +0.021 (better on 3/5 stocks, Wilcoxon p = 0.81).
- DeepLOB vs the best OFI model (CKS+OBI + LR): Macro-F1 (%) -2.00 (better on 1/5 stocks, Wilcoxon p = 0.19); MCC +0.002 (better on 2/5 stocks, Wilcoxon p = 0.81); Directional AUC -0.065 (better on 0/5 stocks, Wilcoxon p = 0.06); ROC-AUC (OvR) +0.024 (better on 3/5 stocks, Wilcoxon p = 0.81).
- TransLOB vs the best OFI model (CKS+OBI + LR): Macro-F1 (%) +6.79 (better on 5/5 stocks, Wilcoxon p = 0.06); MCC +0.114 (better on 5/5 stocks, Wilcoxon p = 0.06); Directional AUC +0.012 (better on 4/5 stocks, Wilcoxon p = 0.12); ROC-AUC (OvR) +0.062 (better on 5/5 stocks, Wilcoxon p = 0.06).
- MLP vs the best OFI model (CKS+OBI + LR): Macro-F1 (%) -19.61 (better on 0/5 stocks, Wilcoxon p = 0.06); MCC -0.279 (better on 0/5 stocks, Wilcoxon p = 0.06); Directional AUC -0.169 (better on 0/5 stocks, Wilcoxon p = 0.06); ROC-AUC (OvR) -0.141 (better on 0/5 stocks, Wilcoxon p = 0.06).
- No model reaches the last-move baseline on macro-F1 (79.54; best model TransLOB 79.29): the released labels largely repeat the latest mid-price move.

Five test stocks allow at most p = 0.0625 (Wilcoxon) - read gaps, stock wins and seed spread together. Full table: rq1_tests.csv.

## 2. Which LOB levels matter

- TransLOB, Macro-F1 (%): best at N = 2 (80.77); N 1 -> 10 changes it by -1.38; smallest N within 1 of the best: 1 (1 seed).
- DeepLOB, Macro-F1 (%): best at N = 10 (70.49); N 1 -> 10 changes it by +12.31; smallest N within 1 of the best: 10 (1 seed).
- CNN, Macro-F1 (%): best at N = 10 (70.23); N 1 -> 10 changes it by +12.26; smallest N within 1 of the best: 10 (1 seed).
- MLP, Macro-F1 (%): best at N = 2 (58.75); N 1 -> 10 changes it by -4.21; smallest N within 1 of the best: 2.
- CKS OFI + LR, Macro-F1 (%): best at N = 5 (69.43); N 1 -> 10 changes it by +10.77; smallest N within 1 of the best: 5.
- TransLOB, MCC: best at N = 2 (0.711); N 1 -> 10 changes it by -0.021; smallest N within 0.01 of the best: 1 (1 seed).
- DeepLOB, MCC: best at N = 10 (0.577); N 1 -> 10 changes it by +0.166; smallest N within 0.01 of the best: 10 (1 seed).
- CNN, MCC: best at N = 10 (0.573); N 1 -> 10 changes it by +0.165; smallest N within 0.01 of the best: 10 (1 seed).
- MLP, MCC: best at N = 2 (0.398); N 1 -> 10 changes it by -0.087; smallest N within 0.01 of the best: 2.
- CKS OFI + LR, MCC: best at N = 5 (0.531); N 1 -> 10 changes it by +0.160; smallest N within 0.01 of the best: 5.

- Integrated Gradients, CKS OFI + LR: level 1 17.1%, levels 1-3 52.9%, levels 6-10 21.0%.
- Integrated Gradients, MLP: level 1 13.1%, levels 1-3 38.0%, levels 6-10 42.7%.
- Integrated Gradients, CNN: level 1 18.3%, levels 1-3 44.7%, levels 6-10 35.4%.
- Integrated Gradients, DeepLOB: level 1 20.5%, levels 1-3 47.4%, levels 6-10 35.4%.
- Integrated Gradients, TransLOB: level 1 57.6%, levels 1-3 74.4%, levels 6-10 15.6%.

## 3. Which history lengths matter

- TransLOB, Macro-F1 (%): best at T = 50 (79.50); T 10 -> 100 changes it by +0.16; smallest T within 1 of the best: 10 (1 seed).
- DeepLOB, Macro-F1 (%): best at T = 20 (71.69); T 10 -> 100 changes it by -1.20; smallest T within 1 of the best: 20 (1 seed).
- CNN, Macro-F1 (%): best at T = 20 (71.30); T 10 -> 100 changes it by -0.87; smallest T within 1 of the best: 10 (1 seed).
- MLP, Macro-F1 (%): best at T = 10 (65.97); T 10 -> 100 changes it by -13.08; smallest T within 1 of the best: 10.
- CKS OFI + LR, Macro-F1 (%): best at T = 20 (69.41); T 10 -> 100 changes it by +0.04; smallest T within 1 of the best: 10.
- TransLOB, MCC: best at T = 50 (0.692); T 10 -> 100 changes it by +0.002; smallest T within 0.01 of the best: 10 (1 seed).
- DeepLOB, MCC: best at T = 20 (0.592); T 10 -> 100 changes it by -0.014; smallest T within 0.01 of the best: 20 (1 seed).
- CNN, MCC: best at T = 20 (0.588); T 10 -> 100 changes it by -0.008; smallest T within 0.01 of the best: 10 (1 seed).
- MLP, MCC: best at T = 10 (0.498); T 10 -> 100 changes it by -0.201; smallest T within 0.01 of the best: 10.
- CKS OFI + LR, MCC: best at T = 20 (0.531); T 10 -> 100 changes it by +0.000; smallest T within 0.01 of the best: 10.

- Integrated Gradients, MLP: share on the newest snapshots - last 1: 10.0%, last 5: 22.5%, last 10: 27.6%, last 20: 36.2%, last 50: 60.8%.
- Integrated Gradients, CNN: share on the newest snapshots - last 1: 9.2%, last 5: 46.8%, last 10: 72.4%, last 20: 83.7%, last 50: 91.4%.
- Integrated Gradients, DeepLOB: share on the newest snapshots - last 1: 10.9%, last 5: 50.6%, last 10: 72.1%, last 20: 85.4%, last 50: 96.2%.
- Integrated Gradients, TransLOB: share on the newest snapshots - last 1: 21.3%, last 5: 68.8%, last 10: 80.5%, last 20: 88.3%, last 50: 95.2%.
- Integrated Gradients, CKS OFI + LR: share per OFI window - last 1: 47.4%, last 2: 25.2%, last 5: 4.2%, last 10: 5.9%, last 20: 4.4%, last 50: 5.2%, last 99: 7.7%.

Notes: TransLOB / DeepLOB / CNN depth and history points are seed 0 only; DeepLOB has no T = 10 point (it needs T >= 19); MLP points are the mean of 3 seeds; the OFI sweeps use the CKS features. The per-stock last-move values are the mean of days 9 and 10.
