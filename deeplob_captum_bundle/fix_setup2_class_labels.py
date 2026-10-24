#!/usr/bin/env python3
"""Correct FI-2010 class *names* in DeepLOB output reports without retraining.

Run from any directory, pointing --bundle-dir at the folder containing
reproduce_setup2.py, pairwise_transfer.py, setup2_results/, and setup2_smoke/.
Numeric labels and metric values are not changed.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

OLD_NEW = {
    'target_names=["down", "stationary", "up"]':
        'target_names=["up", "stationary", "down"]',
    '"label_mapping": {"source_1": "down (0)", "source_2": "stationary (1)", "source_3": "up (2)"}':
        '"label_mapping": {"source_1": "up (0)", "source_2": "stationary (1)", "source_3": "down (2)"}',
    '0=down, 1=stationary, 2=up': '0=up, 1=stationary, 2=down',
}


def patch_text(path: Path, old: str, new: str) -> bool:
    if not path.exists():
        return False
    content = path.read_text(encoding="utf-8")
    if old in content:
        path.write_text(content.replace(old, new), encoding="utf-8")
        print(f"PATCHED source: {path}")
        return True
    if new in content:
        print(f"Already correct: {path}")
        return False
    raise RuntimeError(f"Could not find expected class-label text in {path}: {old!r}")


def swap_csv_labels(path: Path, kind: str) -> bool:
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    if not rows:
        return False
    changed = False
    mapping = ({"down": "up", "up": "down"} if kind == "report" else
               {"true_down": "true_up", "true_up": "true_down",
                "pred_down": "pred_up", "pred_up": "pred_down"})
    for row in rows:
        for i, value in enumerate(row):
            if value in mapping:
                row[i] = mapping[value]
                changed = True
    if changed:
        with path.open("w", newline="", encoding="utf-8") as f:
            csv.writer(f, lineterminator="\n").writerows(rows)
        print(f"RELABELED report names (values unchanged): {path}")
    return changed


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bundle-dir", required=True, type=Path,
                    help="Folder containing reproduce_setup2.py and pairwise_transfer.py")
    args = ap.parse_args()
    bundle = args.bundle_dir.resolve()
    if not (bundle / "reproduce_setup2.py").exists():
        raise SystemExit(f"No reproduce_setup2.py found in {bundle}")

    setup2 = bundle / "reproduce_setup2.py"
    content = setup2.read_text(encoding="utf-8")
    for old, new in list(OLD_NEW.items())[:2]:
        if old in content:
            content = content.replace(old, new)
            print(f"PATCHED source: {setup2}")
        elif new not in content:
            raise RuntimeError(f"Could not find expected class-label text in {setup2}: {old!r}")
    setup2.write_text(content, encoding="utf-8")

    pairwise = bundle / "pairwise_transfer.py"
    if pairwise.exists():
        patch_text(pairwise, "0=down, 1=stationary, 2=up", "0=up, 1=stationary, 2=down")

    for p in bundle.rglob("classification_report_horizon_*.csv"):
        swap_csv_labels(p, "report")
    for p in bundle.rglob("confusion_matrix_horizon_*.csv"):
        swap_csv_labels(p, "confusion")
    for p in bundle.rglob("run_config.json"):
        try:
            cfg = json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        if "label_mapping" in cfg:
            cfg["label_mapping"] = {
                "source_1": "up (0)",
                "source_2": "stationary (1)",
                "source_3": "down (2)",
            }
            p.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
            print(f"FIXED config mapping: {p}")
    print("Done. No model retraining was performed; numeric labels and aggregate metrics were preserved.")


if __name__ == "__main__":
    main()
