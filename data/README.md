# Data

Raw and processed data are **git-ignored**. Recreate them with:

```bash
python scripts/download_data.py                  # all
python scripts/download_data.py --only fi2010    # one source
```

| Folder | Source | Size | License / notes |
|---|---|---|---|
| `raw/fi2010/` | FI-2010 NoAuction DecPre, via the DeepLOB repo (`data/data.zip`) | 56 MB zip, ~940 MB txt | Research benchmark (Ntakaris et al. 2018); official copy on Fairdata/Etsin |
| `raw/lobench_panel/` | HF `mythezone/LOBench-A-share-processed`, `deidentified_50stock_panel/` | ~56 MB | MIT; manifest status "preview_not_for_release" |
| `raw/lobster/` | LOBSTER free samples (HF mirror `y7pan/lobster-data`), 10 levels, 2012-06-21 | ~607 MB | LOBSTER sample-data terms; academic use |
| `processed/` | `.npy` caches written by the loaders | n/a | regenerated automatically |

Formats are documented in the docstrings of `src/lobrl/data/{fi2010,lobster,lobench}.py`.
Larger datasets that are not downloaded are listed in `../resources.txt`.
