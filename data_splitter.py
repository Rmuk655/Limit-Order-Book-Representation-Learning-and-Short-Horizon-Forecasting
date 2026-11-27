#!/usr/bin/env python3
"""Split each daily FI-2010 file into five per-stock files.

Default input layout is this repository's layout:
    data/raw/fi2010_full/
        Train_Dst_NoAuction_DecPre_CF_1.txt      # day 1
        Test_Dst_NoAuction_DecPre_CF_1.txt       # day 2
        ...
        Test_Dst_NoAuction_DecPre_CF_9.txt       # day 10

The extra Train_Dst_NoAuction_ZScore_CF_7.txt is cumulative and is deliberately
ignored, so it cannot be mistaken for a single day.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np

N_STOCKS = 5
N_ROWS = 149
PRICE_ROWS = np.arange(0, 40, 2)  # ask price, bid price for each of 10 levels
VARIANTS = {"ZScore": "ZScore", "DecPre": "DecPre", "MinMax": "MinMax"}

# The script is intended to be saved in the Project repository root.
REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT_ROOT = REPO_ROOT / "data" / "raw" / "fi2010_full"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "IndividualBenchmarkDatasets"


def load_matrix(path: Path) -> np.ndarray:
    """Load FI-2010 matrix as [149 rows, observations]."""
    raw = np.load(path, allow_pickle=False) if path.suffix.lower() == ".npy" else np.loadtxt(path, dtype=np.float64)
    if raw.ndim != 2:
        raise ValueError(f"{path}: expected 2-D data, got {raw.shape}")
    if raw.shape[0] == N_ROWS:
        return np.asarray(raw, dtype=np.float64)
    if raw.shape[1] == N_ROWS:
        return np.asarray(raw.T, dtype=np.float64)
    raise ValueError(f"{path}: expected one dimension to be {N_ROWS}, got {raw.shape}")


def infer_boundaries(raw: np.ndarray) -> list[int]:
    """Infer boundaries at the four strongest simultaneous price-row jumps.

    Stock IDs are not stored in the FI-2010 matrix, so these are inferred
    boundaries. The score combines all ask/bid price rows (rather than using
    one row only), and the chosen boundaries are printed for inspection.
    """
    n = raw.shape[1]
    if n < N_STOCKS * 1000:
        raise ValueError(f"Only {n} observations; too few to split into {N_STOCKS} stocks safely")

    prices = np.asarray(raw[PRICE_ROWS, :], dtype=np.float64)
    diffs = np.abs(np.diff(prices, axis=1))
    # Normalize each row by its typical within-stream movement, so rows with
    # larger numerical scales do not dominate the boundary score.
    scale = np.nanmedian(diffs, axis=1)
    fallback = np.nanstd(diffs, axis=1)
    scale = np.where(np.isfinite(scale) & (scale > 1e-12), scale, fallback)
    scale = np.where(np.isfinite(scale) & (scale > 1e-12), scale, 1.0)
    score = np.nanmean(diffs / scale[:, None], axis=0)
    score[~np.isfinite(score)] = -np.inf

    # Transition position j means a boundary before observation j+1.
    candidates = np.argpartition(score, - (N_STOCKS - 1))[-(N_STOCKS - 1):]
    starts = sorted((candidates + 1).astype(int).tolist())
    boundaries = [0, *starts, n]
    lengths = np.diff(boundaries)
    min_length = max(1000, int(0.03 * n))
    if len(boundaries) != N_STOCKS + 1 or np.any(lengths < min_length):
        raise ValueError(
            f"Implausible inferred boundaries {boundaries} (lengths={lengths.tolist()}). "
            "Do not trust this split; verify stock boundaries in the source data."
        )
    return boundaries


def identify_daily_files(input_root: Path):
    """Yield (variant, split_name, day_number, path) from the repository's flat layout."""
    if not input_root.is_dir():
        raise FileNotFoundError(
            f"Input folder not found: {input_root}\n"
            "Expected the repository's data/raw/fi2010_full folder. "
            "Pass --input-root if your files are elsewhere."
        )

    patterns = ("*.txt", "*.npy")
    files = sorted({p for pattern in patterns for p in input_root.glob(pattern)})
    found = []
    rx = re.compile(r"^(Train|Test)_Dst_NoAuction_(ZScore|DecPre|MinMax)_CF_(\d+)$", re.I)
    variant_lookup = {v.lower(): v for v in VARIANTS.values()}

    for path in files:
        m = rx.match(path.stem)
        if not m:
            continue
        kind, variant_token, cf_s = m.groups()
        kind = kind.lower()
        variant = variant_lookup.get(variant_token.lower())
        if variant is None:
            continue
        cf = int(cf_s)

        if kind == "train":
            # In this project's full-release layout, Train_CF_1 is Day 1.
            # Other Train_CF_N files (e.g. ZScore_CF_7) are cumulative, not daily.
            if cf != 1:
                print(f"Ignoring cumulative/non-daily file: {path.name}")
                continue
            day, split_name = 1, "Training"
        else:
            # Test_CF_1 corresponds to Day 2, ... Test_CF_9 to Day 10.
            if not 1 <= cf <= 9:
                print(f"Ignoring unexpected test fold: {path.name}")
                continue
            day, split_name = cf + 1, "Testing"
        found.append((variant, split_name, day, path))

    if not found:
        raise FileNotFoundError(
            f"No daily FI-2010 files found directly in {input_root}. Expected names such as "
            "Train_Dst_NoAuction_DecPre_CF_1.txt and Test_Dst_NoAuction_DecPre_CF_1.txt."
        )
    return sorted(found, key=lambda item: (item[0], item[2], item[3].name))


def split_file(path: Path, output_folder: Path, overwrite: bool = True) -> None:
    raw = load_matrix(path)
    boundaries = infer_boundaries(raw)
    lengths = np.diff(boundaries).tolist()

    print(f"\nProcessing: {path.name}")
    print(f"  matrix shape [rows, observations]: {raw.shape}")
    print(f"  inferred boundaries: {boundaries}")
    print(f"  observations per stock: {lengths}")
    output_folder.mkdir(parents=True, exist_ok=True)

    for stock_idx in range(N_STOCKS):
        start, end = boundaries[stock_idx], boundaries[stock_idx + 1]
        output_path = output_folder / f"stock{stock_idx + 1}.txt"
        if output_path.exists() and not overwrite:
            raise FileExistsError(f"Refusing to overwrite existing file: {output_path}")
        np.savetxt(output_path, raw[:, start:end], fmt="%.10g")
        print(f"  wrote {output_path.name}: shape={(N_ROWS, end - start)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT_ROOT,
                        help="Folder containing daily Train/Test FI-2010 files")
    parser.add_argument("--output-root", type=Path, default=None,
                        help="Destination root for per-stock text files (default: IndividualBenchmarkDatasets, "
                             "or IndividualBenchmarkDatasetsComplete with --model-layout)")
    parser.add_argument("--no-overwrite", action="store_true",
                        help="Fail if any target stock file already exists")
    parser.add_argument("--model-layout", action="store_true",
                        help="Write the layout read by models/*.py: IndividualBenchmarkDatasetsComplete/<variant>/"
                             "Training/Day 0 (day 1) and Testing/Day 0..8 (days 2-10), as in the release's CF folds")
    args = parser.parse_args()

    default_root = REPO_ROOT / "IndividualBenchmarkDatasetsComplete" if args.model_layout else DEFAULT_OUTPUT_ROOT
    input_root = args.input_root.expanduser().resolve()
    output_root = (args.output_root or default_root).expanduser().resolve()
    print(f"Input:  {input_root}")
    print(f"Output: {output_root}")

    files = identify_daily_files(input_root)
    count = 0
    for variant, split_name, day, path in files:
        # --model-layout numbers folders like the release: Train_CF_1 -> Training/Day 0, Test_CF_k -> Testing/Day k-1
        folder_day = (day - 1 if split_name == "Training" else day - 2) if args.model_layout else day
        destination = output_root / variant / split_name / f"Day {folder_day}"
        split_file(path, destination, overwrite=not args.no_overwrite)
        count += 1

    print(f"\nFinished: split {count} daily source files.")
    print(f"Output directory: {output_root}")
    print("Note: stock boundaries are inferred heuristically, not read from stock-ID metadata.")


if __name__ == "__main__":
    main()
