# Notebooks

Exploratory analysis only (data inspection, plots). Final experiments live in `scripts/` so they are reproducible.
Import shared code from the package after `pip install -e .`:

```python
from lobrl.data import get_fi2010, fi2010_arrays, load_lobster, load_lobench   # see docs/DATA.md for FI-2010
```

`load_fi2010` (DeepLOB-repo files, stock-major training file) is legacy: do not slice it by row position.

`train_cnn.ipynb` is a short driver for the 2D CNN in `lobrl.cnn` (DeepLOB front end, temporal-convolution head).
It uses the shared `get_fi2010` split (days 1-7 / 8 / 9-10); the same runs are available from
`python scripts/train_cnn.py` (add `--sweep` for the depth/history/horizon grid). Results: `results/cnn/`.
