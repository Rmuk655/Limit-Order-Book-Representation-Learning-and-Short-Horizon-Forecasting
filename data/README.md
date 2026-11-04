# Data

For a simple explanation of the downloaded FI-2010 files, features, labels, and folds, read the [FI-2010 dataset guide](FI2010_README.md).

Raw and processed data are **git-ignored**. Recreate them with:

```bash
python scripts/download_data.py                  # all
python scripts/download_data.py fi2010           # one source
python scripts/download_data.py fi2010_full      # official FI-2010 release (not in the default set)
```

| Folder | Source | Size | License / notes |
|---|---|---|---|
| `raw/fi2010/` | FI-2010 NoAuction DecPre, via the DeepLOB repo (`data/data.zip`) | 56 MB zip, ~940 MB txt | Research benchmark (Ntakaris et al. 2018); official copy on Fairdata/Etsin |
| `raw/fi2010_full/` | Official FI-2010 release (Etsin/Fairdata `73eb48d7-…`), only NoAuction **DecPre** and **ZScore**: `Train_CF_1` (= day 1), `Test_CF_1…9` (= days 2–10), plus ZScore `Train_CF_7`. Checksums in `SHA256SUMS` | 1.86 GB zip, ~2.5 GB txt | Research benchmark (Ntakaris et al. 2018). The server drops long downloads and cannot resume; the files we need come before the usual cut, and each is CRC-checked |
| `raw/lobench_panel/` | HF `mythezone/LOBench-A-share-processed`, `deidentified_50stock_panel/` | ~56 MB | MIT; manifest status "preview_not_for_release" |
| `raw/lobster/` | LOBSTER free samples (HF mirror `y7pan/lobster-data`), 10 levels, 2012-06-21 | ~607 MB | LOBSTER sample-data terms; academic use |
| `processed/` | `.npy` caches written by the loaders and by `fi2010_full` (`processed/fi2010_full/`) | n/a | regenerated automatically |

Formats are documented in `src/lobrl/data.py`.
Larger datasets that are not downloaded are listed in `../resources.txt`.
