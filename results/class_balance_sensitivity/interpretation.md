# Class-balance sensitivity: preliminary interpretation

Historical-pattern classification diagnostic on the all-past label, not future forecasting.

Natural training proportions (n=251,285): up 40.05%, flat 19.90%, down 40.05%.
The `moderate` target (0.40/0.20/0.40) is approximately natural: every class is within 2 percentage points of its measured share.

Test results (days 9-10, final-epoch checkpoint; deltas vs `moderate`):

| condition | macro-F1 | dF1 | MCC | dMCC | recall down/flat/up | predicted share down/flat/up |
|---|---|---|---|---|---|---|
| balanced | 0.7724 | -0.0198 | 0.6576 | -0.0301 | 0.726/0.865/0.732 | 0.338/0.334/0.328 |
| moderate | 0.7922 | +0.0000 | 0.6877 | +0.0000 | 0.758/0.877/0.747 | 0.345/0.336/0.319 |
| flat_dominant | 0.6953 | -0.0969 | 0.5672 | -0.1205 | 0.577/0.936/0.609 | 0.263/0.461/0.276 |
| flat_rare | 0.7986 | +0.0064 | 0.6958 | +0.0081 | 0.816/0.774/0.798 | 0.379/0.273/0.348 |
| natural | 0.7917 | -0.0005 | 0.6842 | -0.0035 | 0.775/0.843/0.755 | 0.362/0.308/0.330 |

Caveat: each condition was trained once with one seed, so these differences are preliminary sensitivity evidence only. They do not estimate training-seed uncertainty, and differences of the size seen between seeds cannot be distinguished from effects of the weighting.
Weights change effective loss contributions only; dataset class counts, validation and test distributions are unchanged. Validation loss is unweighted cross-entropy.

Init note: condition(s) ['natural'] start from different initial weights (same seed, trained on another machine/torch build); batch order, data and labels are identical.
