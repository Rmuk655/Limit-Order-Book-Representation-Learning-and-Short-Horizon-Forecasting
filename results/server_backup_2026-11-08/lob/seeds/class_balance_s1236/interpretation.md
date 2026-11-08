# Class-balance sensitivity: preliminary interpretation

Historical-pattern classification diagnostic on the all-past label, not future forecasting.

Natural training proportions (n=251,285): up 40.05%, flat 19.90%, down 40.05%.
The `moderate` target (0.40/0.20/0.40) is approximately natural: every class is within 2 percentage points of its measured share.

Test results (days 9-10, final-epoch checkpoint; deltas vs `moderate`):

| condition | macro-F1 | dF1 | MCC | dMCC | recall down/flat/up | predicted share down/flat/up |
|---|---|---|---|---|---|---|
| balanced | 0.7768 | -0.0208 | 0.6648 | -0.0295 | 0.728/0.882/0.728 | 0.340/0.341/0.319 |
| moderate | 0.7976 | +0.0000 | 0.6943 | +0.0000 | 0.802/0.863/0.727 | 0.380/0.314/0.306 |
| flat_dominant | 0.6813 | -0.1163 | 0.5453 | -0.1490 | 0.581/0.935/0.568 | 0.285/0.450/0.265 |
| flat_rare | 0.7887 | -0.0089 | 0.6804 | -0.0139 | 0.808/0.741/0.804 | 0.387/0.248/0.366 |

Caveat: each condition was trained once with one seed, so these differences are preliminary sensitivity evidence only. They do not estimate training-seed uncertainty, and differences of the size seen between seeds cannot be distinguished from effects of the weighting.
Weights change effective loss contributions only; dataset class counts, validation and test distributions are unchanged. Validation loss is unweighted cross-entropy.
