#!/usr/bin/env python3
"""FI-2010 DeepLOB-style future label: compare the mean of the NEXT k mids with the CURRENT mid.

    python run_rq3_deeplob_label_local.py --k 10 20

For an input window ending at reference row e (current mid = mid[e]):
    S = mean(mid[e+1 : e+k+1]) / mid[e] - 1        classes: 0=down, 1=flat, 2=up (|S| <= tol is flat)
The label horizon equals k (as in the DeepLOB paper). Everything else (split, normalisation,
model, training loop, metrics) is the code of run_rq3_horizon_local.py, reused unchanged.
Each k writes results/rq3_deeplob_label_k<k>_local/. Extra flags (--epochs, --seed, ...) are passed through.
"""
import argparse
import sys

import numpy as np

import run_rq3_horizon_local as base


def generate_labels(part, k, h, history, zero_tolerance, threshold_price_units=0.0):
    """Refs e and labels mean(mid[e+1..e+k]) / mid[e] - 1 inside each stock-day segment (h == k)."""
    mid = np.asarray(part["mid"], dtype=np.float64)
    seg = np.asarray(part["segment"])
    n = len(mid)
    starts = np.flatnonzero(np.r_[True, seg[1:] != seg[:-1]])
    all_refs, all_y, all_score, all_lo, all_hi = [], [], [], [], []
    for i, lo in enumerate(starts):
        hi = int(starts[i + 1]) if i + 1 < len(starts) else n
        refs = np.arange(lo + history - 1, hi - k, dtype=np.int64)  # e+k must stay inside the segment
        if refs.size == 0:
            continue
        prefix = np.r_[0.0, np.cumsum(mid[lo:hi], dtype=np.float64)]
        sums = prefix[refs + k + 1 - lo] - prefix[refs + 1 - lo]
        rel_move = sums / k / mid[refs] - 1.0
        rel_threshold = np.maximum(zero_tolerance, threshold_price_units / mid[refs])
        y = np.full(len(refs), 1, dtype=np.int64)
        y[rel_move < -rel_threshold] = 0
        y[rel_move > rel_threshold] = 2
        all_refs.append(refs); all_y.append(y); all_score.append(rel_move)
        all_lo.append(refs + 1); all_hi.append(refs + k)
    if not all_refs:
        raise ValueError(f"No eligible windows for k={k}; check history and segment lengths")
    return (np.concatenate(all_refs), np.concatenate(all_y), np.concatenate(all_score),
            np.concatenate(all_lo), np.concatenate(all_hi))


_orig_frame = base.make_label_frame


def make_label_frame(part, refs, y, scores, left, right, split_name, k):
    df = _orig_frame(part, refs, y, scores, left, right, split_name, k)
    df["reference_mid_price"] = part["mid"][left - 1]  # current mid mid[e], not mid[e+k]
    return df


base.generate_labels = generate_labels
base.make_label_frame = make_label_frame
base.LABEL_NAME = "deeplob_future"

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--k", type=int, nargs="+", default=[10, 20], help="label horizon(s) k (= h); default %(default)s")
    ours, rest = p.parse_known_args()
    for k in ours.k:
        sys.argv = [sys.argv[0], "--horizon", str(k), "--k-values", str(k),
                    "--out-dir", f"results/rq3_deeplob_label_k{k}_local", *rest]
        base.main()
