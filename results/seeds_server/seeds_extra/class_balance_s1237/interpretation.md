# Class-balance sensitivity: preliminary interpretation

Historical-pattern classification diagnostic on the all-past label, not future forecasting.

Natural training proportions (n=251,285): up 40.05%, flat 19.90%, down 40.05%.
The `moderate` target (0.40/0.20/0.40) is approximately natural: every class is within 2 percentage points of its measured share.

Test results (days 9-10, final-epoch checkpoint; deltas vs `moderate`):

| condition | macro-F1 | dF1 | MCC | dMCC | recall down/flat/up | predicted share down/flat/up |
|---|---|---|---|---|---|---|
| balanced | 0.7929 | -0.0046 | 0.6892 | -0.0044 | 0.737/0.888/0.761 | 0.330/0.340/0.331 |
| moderate | 0.7975 | +0.0000 | 0.6936 | +0.0000 | 0.774/0.854/0.765 | 0.355/0.314/0.331 |
| flat_dominant | 0.7223 | -0.0753 | 0.5961 | -0.0974 | 0.612/0.918/0.664 | 0.284/0.409/0.307 |
| flat_rare | 0.7967 | -0.0009 | 0.6933 | -0.0003 | 0.820/0.740/0.817 | 0.391/0.246/0.362 |

Caveat: each condition was trained once with one seed, so these differences are preliminary sensitivity evidence only. They do not estimate training-seed uncertainty, and differences of the size seen between seeds cannot be distinguished from effects of the weighting.
Weights change effective loss contributions only; dataset class counts, validation and test distributions are unchanged. Validation loss is unweighted cross-entropy.
