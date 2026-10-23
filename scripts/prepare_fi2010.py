"""Build data/processed/fi2010.npz (all 10 days, DecPre LOB, released labels, stock/day ids) and print
the split sizes. Needs `python scripts/download_data.py fi2010_full`.

    python scripts/prepare_fi2010.py
"""
import numpy as np

from lobrl.data import FI_SPLIT, build_fi2010

z = np.load(build_fi2010())
print("rows", len(z["day"]), "| lob", z["lob"].shape, "| labels", z["y"].shape)
for name, days in FI_SPLIT.items():
    m = np.isin(z["day"], days)
    print(f"{name:6s} days {days}: {m.sum():,} rows, k=10 events up/flat/down {np.bincount(z['y'][m, 0], minlength=3)}")
