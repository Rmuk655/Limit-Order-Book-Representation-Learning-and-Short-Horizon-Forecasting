"""Prepare per-stock files for the CNN's configured single-day experiment.

Run from the repository root: python scripts/prepare_cnn_data.py
Day 1 is Train_CF_1; day d >= 2 is Test_CF_(d-1). Cumulative training
files are deliberately never used. Output split names describe experiment roles.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lobrl.data import stock_bounds


DEFAULT_SOURCE = ROOT / "data/published/BenchmarkDatasets/BenchmarkDatasets/BenchmarkDatasets/NoAuction"
VARIANTS = {"ZScore": "1.NoAuction_Zscore", "MinMax": "2.NoAuction_MinMax", "DecPre": "3.NoAuction_DecPre"}


def daily_path(source_root, variant, day):
    kind, fold = ("Train", 1) if day == 1 else ("Test", day - 1)
    folder_variant = "Zscore" if variant == "ZScore" else variant
    split = "Training" if day == 1 else "Testing"
    return (Path(source_root) / VARIANTS[variant] / f"NoAuction_{folder_variant}_{split}"
            / f"{kind}_Dst_NoAuction_{variant}_CF_{fold}.txt")


def prepare_files(source_root, data_dir, train_day=6, test_days=(7, 8), stocks=(1, 2, 3, 4, 5), variant="ZScore"):
    if train_day in test_days or len(set(test_days)) != len(test_days):
        raise ValueError("Training and testing days must be disjoint and unique")
    if any(day not in range(1, 11) for day in (train_day, *test_days)):
        raise ValueError("Source trading days must be in 1..10")
    if not stocks or any(stock not in range(1, 6) for stock in stocks):
        raise ValueError("Stock IDs must be in 1..5")
    jobs = [("Training", train_day), *[("Testing", day) for day in test_days]]
    # Check every required source before creating output.
    for _, day in jobs:
        for norm in {variant, "DecPre"}:
            path = daily_path(source_root, norm, day)
            if not path.is_file():
                raise FileNotFoundError(f"Missing daily source file: {path}")
    manifest = []
    for split, day in jobs:
        source = daily_path(source_root, variant, day)
        raw = np.loadtxt(source, dtype=np.float64, ndmin=2)
        reference = raw if variant == "DecPre" else np.loadtxt(daily_path(source_root, "DecPre", day), dtype=np.float64, ndmin=2)
        if raw.shape[0] != 149 or raw.shape != reference.shape:
            raise ValueError(f"Expected matching 149-row matrices for day {day}")
        if not np.array_equal(raw[144:], reference[144:]):
            raise ValueError(f"Label order differs between {variant} and DecPre for day {day}")
        # Use positive DecPre prices and the boundary rule validated in the
        # local data audit; normalized ZScore prices may be negative.
        bounds = stock_bounds(reference[:40].T)
        if len(bounds) != 6 or np.any(np.diff(bounds) < 1000):
            raise ValueError(f"Invalid five-stock boundaries for day {day}: {bounds.tolist()}")
        print(f"Day {day}: {source.name}; stock lengths {np.diff(bounds).tolist()}", flush=True)
        for stock in stocks:
            destination = Path(data_dir) / split / f"Day {day}" / f"stock{stock}.txt"
            record = dict(day=day, split=split, stock=stock, source=str(source),
                          start=int(bounds[stock - 1]), end=int(bounds[stock]), output=str(destination))
            if destination.exists():
                print(f"  Keeping existing {destination}", flush=True)
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            np.savetxt(destination, raw[:, bounds[stock - 1]:bounds[stock]], fmt="%.10g")
            manifest.append(record)
        del raw, reference
    output = Path(data_dir)
    if manifest:
        # Record only files created by this invocation, without relabeling any
        # pre-existing files as generated from these sources.
        log = output / "preparation_manifest.jsonl"
        with log.open("a", encoding="utf-8") as stream:
            for record in manifest:
                stream.write(json.dumps(record) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "IndividualBenchmarkDatasets/ZScore")
    parser.add_argument("--variant", choices=VARIANTS, default="ZScore")
    parser.add_argument("--train-day", type=int, default=6)
    parser.add_argument("--test-days", type=int, nargs="+", default=[7, 8])
    parser.add_argument("--stocks", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    args = parser.parse_args()
    records = prepare_files(**vars(args))
    print(f"Created {len(records)} stock files under {args.data_dir}")


if __name__ == "__main__":
    main()
