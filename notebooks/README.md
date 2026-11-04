# Notebooks

Exploratory analysis only (data inspection, plots). Final experiments live in `scripts/` so they are reproducible.
Import shared code from the package after `pip install -e .`:

```python
from lobrl.data import get_fi2010, fi2010_arrays, load_lobster, load_lobench   # see docs/DATA.md for FI-2010
```

`load_fi2010` (DeepLOB-repo files, stock-major training file) is legacy: do not slice it by row position.

`train_cnn.ipynb` follows the nine-section common per-stock FI-2010 protocol in
`lobrl.cnn_benchmark`, retaining the temporal architecture in `lobrl.cnn`.
Defaults read `IndividualBenchmarkDatasets/ZScore/Training/Day 6/stockK.txt`
and `Testing/Day 7/stockK.txt`, `Testing/Day 8/stockK.txt` for stocks 1-5.
Configure feature rows, horizon, lookback, optimizer, and other settings in `CFG`.
Each stock trains independent Standard CE and Weighted CE models. Windows never
cross files; supplied labels are aligned to the window endpoint. No plots run
by default. One combined table and per-run confusion CSVs are saved under
`cnn_results_all_stocks/`. Run all cells from a fresh kernel after supplying the
per-stock files. Splitter stock boundaries and source fold/day mapping must be
validated separately.

The older validation-based combined-file experiment and checkpoint/plot helpers
remain available in `lobrl.cnn` and `lobrl.cnn_plots` for previous saved runs.

To generate the default CNN per-stock inputs from the downloaded published
release, run `python scripts/prepare_cnn_data.py` from the repository root.
This uses actual trading days (Day 6 = Test_CF_5), writes the selected training
and testing folders, and records source slices in a preparation manifest.
Existing per-stock files are preserved. Use `--help` for custom settings.

The optional RQ1 cells at the end of `train_cnn.ipynb` reuse `BenchmarkConfig`
with `dataclasses.replace` for depth (1/2/5/10 levels) and history
(1/10/20/50/100 observations) sweeps. Run Imports and Configuration, then the
RQ1 cells; set `RUN_RQ1=True` to train. Defaults use one seed (80 fits); three
seeds give 240 fits. All conditions use book features only and identical target
endpoints through `common_lookback`. Results and per-condition confusion CSVs
go to `cnn_rq1_results/`, preserving the original benchmark outputs.
