"""Normalisation schemes compared in the robustness study.

All normalisers are fit on the training split only.

* FeatureZScore : independent mean/std per column (FI-2010 / DeepLOB default).
                  Breaks the ordering ask_1 < ask_2 < ... across levels.
* GlobalZScore  : one mean/std shared by all price columns and one shared by all
                  volume columns (LOBench, Zhong et al. 2025). Preserves level ordering.
"""
from __future__ import annotations

import numpy as np


def price_volume_columns(n_levels: int) -> tuple[np.ndarray, np.ndarray]:
    cols = np.arange(4 * n_levels).reshape(n_levels, 4)
    prices = cols[:, [0, 2]].ravel()
    volumes = cols[:, [1, 3]].ravel()
    return np.sort(prices), np.sort(volumes)


class FeatureZScore:
    def fit(self, x: np.ndarray) -> "FeatureZScore":
        self.mean_ = x.mean(axis=0)
        self.std_ = x.std(axis=0) + 1e-8
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean_) / self.std_


class GlobalZScore:
    def __init__(self, n_levels: int):
        self.price_cols, self.volume_cols = price_volume_columns(n_levels)

    def fit(self, x: np.ndarray) -> "GlobalZScore":
        p, v = x[:, self.price_cols], x[:, self.volume_cols]
        self.p_mean_, self.p_std_ = p.mean(), p.std() + 1e-8
        self.v_mean_, self.v_std_ = v.mean(), v.std() + 1e-8
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        out = np.array(x, dtype=np.float64, copy=True)
        out[:, self.price_cols] = (out[:, self.price_cols] - self.p_mean_) / self.p_std_
        out[:, self.volume_cols] = (out[:, self.volume_cols] - self.v_mean_) / self.v_std_
        return out
