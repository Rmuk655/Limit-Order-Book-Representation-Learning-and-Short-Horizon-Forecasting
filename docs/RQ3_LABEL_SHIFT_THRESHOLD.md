# RQ3: Label temporal composition and threshold

The GitHub Actions workflow `.github/workflows/rq3-label-shift-threshold.yml` runs six DeepLOB conditions: q = 0, 5, 10 crossed with flat thresholds of 0 and 1 tick.

## Target definition

For reference row e, define the current mid-price as m[e]. The 10-row label interval is:

- q = 10: rows e-9 through e (all historical/current)
- q = 5: rows e-4 through e+5 (five historical/current and five future)
- q = 0: rows e+1 through e+10 (all future)

The label is the sign of mean(mid-price in that interval) minus m[e]. Labels are 0 = up, 1 = flat, 2 = down. For threshold tau, moves in [-tau,+tau] are flat.

DeepLOB always receives the preceding 100 LOB rows ending at e. The input definition is held fixed; q changes the label's temporal composition. q=0 is a future target, q=5 is mixed, and q=10 is a past-only diagnostic, not a causal forecast.

**These are custom labels derived from raw FI-2010 mid-prices, not the released FI-2010 label columns.** The supplied columns cannot be re-thresholded in raw price ticks while maintaining the fixed reference definition shown in the experiment.

## Tick-size caveat

The workflow defaults to one tick = 0.01 raw FI-2010 price units. Verify this convention against the specific FI-2010 instrument-price units before treating the 1-tick variant as exchange-calibrated. The threshold is configurable via `--tick-size` in the script and is recorded in each run configuration.

The aggregate step checks a required invariant: widening a symmetric flat band from zero to one tick cannot reduce the flat-class proportion for the same q. This catches a label-generation or plotting error.

## Protocol

- Train: days 1-7; validation: day 8; test: days 9-10.
- Stock/day boundaries are kept intact; neither model inputs nor target intervals cross a segment.
- Feature-wise z-score is fit on training-day rows only.
- DeepLOB: 10 levels, 100-row input, batch 128, Adam 1e-4, seed 1234, weighted cross-entropy.
- Best checkpoint: highest validation macro-F1.
- GitHub Actions defaults to 30,000 stratified training references per condition for CPU-runner feasibility. Dispatch with `max_train_samples=0` to use all valid training references; this may take considerably longer.

Download the final artifact `rq3-label-shift-threshold-final` from the Actions run. It contains the combined result CSV, training/test class proportions, and plots of macro-F1/MCC against q.
