# Notebooks

Exploratory analysis only (data inspection, plots). Final experiments live in `scripts/` so they are reproducible.
Import shared code from the package after `pip install -e .`:

```python
from lobrl.data import get_fi2010, fi2010_arrays, load_lobster, load_lobench   # see docs/DATA.md for FI-2010
```

`load_fi2010` (DeepLOB-repo files, stock-major training file) is legacy: do not slice it by row position.
