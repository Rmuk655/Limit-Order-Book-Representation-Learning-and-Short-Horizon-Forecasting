# Class-balance sensitivity: preliminary interpretation

Historical-pattern classification diagnostic on the all-past label, not future forecasting.

Natural training proportions (n=251,285): up 40.05%, flat 19.90%, down 40.05%.
The `moderate` target (0.40/0.20/0.40) is approximately natural: every class is within 2 percentage points of its measured share.

Test results (days 9-10, final-epoch checkpoint; deltas vs `moderate`):

| condition | macro-F1 | dF1 | MCC | dMCC | recall down/flat/up | predicted share down/flat/up |
|---|---|---|---|---|---|---|
| balanced | 0.7935 | -0.0007 | 0.6875 | +0.0002 | 0.774/0.851/0.755 | 0.357/0.314/0.329 |
| moderate | 0.7942 | +0.0000 | 0.6873 | +0.0000 | 0.799/0.820/0.758 | 0.380/0.290/0.330 |
| flat_dominant | 0.6973 | -0.0969 | 0.5632 | -0.1241 | 0.588/0.920/0.617 | 0.280/0.428/0.292 |
| flat_rare | 0.7897 | -0.0045 | 0.6819 | -0.0054 | 0.795/0.744/0.817 | 0.377/0.248/0.375 |

Caveat: each condition was trained once with one seed, so these differences are preliminary sensitivity evidence only. They do not estimate training-seed uncertainty, and differences of the size seen between seeds cannot be distinguished from effects of the weighting.
Weights change effective loss contributions only; dataset class counts, validation and test distributions are unchanged. Validation loss is unweighted cross-entropy.
