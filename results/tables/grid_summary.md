# DeepLOB sensitivity grid (day 9 + day 10 test pooled, mean ± std over seeds)


Protocol: released z-score files, batch 64, lr 1e-4, up to 20 epochs, patience 5 on validation macro-F1.


### Depth (levels), h=10, T=100

| Levels | Weighted CE, macro-F1 | Plain CE, macro-F1 |
|---|---|---|
| 1 | 0.581 ± 0.001 (n=3) | 0.569 ± 0.004 (n=3) |
| 2 | 0.620 ± 0.002 (n=3) | 0.627 ± 0.001 (n=3) |
| 3 | 0.652 ± 0.001 (n=3) | 0.659 ± 0.002 (n=3) |
| 5 | 0.680 ± 0.006 (n=3) | 0.691 ± 0.003 (n=3) |
| 10 | 0.704 ± 0.008 (n=3) | 0.708 ± 0.006 (n=3) |

### History window T, h=10, L=10

| T | Weighted CE, macro-F1 | Plain CE, macro-F1 |
|---|---|---|
| 20 | 0.709 ± 0.003 (n=3) | 0.703 ± 0.002 (n=3) |
| 50 | 0.702 ± 0.006 (n=3) | 0.703 ± 0.005 (n=3) |
| 100 | 0.704 ± 0.008 (n=3) | 0.708 ± 0.006 (n=3) |

### Horizon h, L=10, T=100

| Horizon (events) | Weighted CE, macro-F1 | Plain CE, macro-F1 |
|---|---|---|
| 10 | 0.704 ± 0.008 (n=3) | 0.708 ± 0.006 (n=3) |
| 20 | 0.621 ± 0.004 (n=3) | 0.619 ± 0.002 (n=3) |
| 30 | 0.693 ± 0.004 (n=3) | 0.689 ± 0.003 (n=3) |
| 50 | 0.743 ± 0.002 (n=3) | 0.739 ± 0.007 (n=3) |
| 100 | 0.745 ± 0.006 (n=3) | 0.750 ± 0.001 (n=3) |
