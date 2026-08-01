"""Data-drift detection: Population Stability Index (PSI) + KS statistic."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index between two samples of one feature."""
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    quantiles = np.linspace(0, 1, bins + 1)
    edges = np.unique(np.quantile(ref, quantiles))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    ref_pct = np.histogram(ref, edges)[0] / len(ref)
    cur_pct = np.histogram(cur, edges)[0] / len(cur)
    eps = 1e-6
    ref_pct = np.clip(ref_pct, eps, None)
    cur_pct = np.clip(cur_pct, eps, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def ks_statistic(reference: np.ndarray, current: np.ndarray) -> float:
    """Two-sample Kolmogorov–Smirnov statistic (max CDF gap)."""
    ref = np.sort(np.asarray(reference, dtype=float))
    cur = np.sort(np.asarray(current, dtype=float))
    grid = np.concatenate([ref, cur])
    cdf_ref = np.searchsorted(ref, grid, side="right") / len(ref)
    cdf_cur = np.searchsorted(cur, grid, side="right") / len(cur)
    return float(np.max(np.abs(cdf_ref - cdf_cur)))


@dataclass
class FeatureDrift:
    feature: str
    psi: float
    ks: float
    drifted: bool


@dataclass
class DriftReport:
    features: List[FeatureDrift]
    psi_threshold: float

    @property
    def n_drifted(self) -> int:
        return sum(1 for f in self.features if f.drifted)

    @property
    def any_drift(self) -> bool:
        return self.n_drifted > 0

    def as_dict(self) -> dict:
        return {"psi_threshold": self.psi_threshold, "n_drifted": self.n_drifted,
                "features": [{"feature": f.feature, "psi": round(f.psi, 4),
                              "ks": round(f.ks, 4), "drifted": f.drifted}
                             for f in self.features]}


def detect_drift(reference: pd.DataFrame, current: pd.DataFrame,
                 psi_threshold: float = 0.2) -> DriftReport:
    feats = []
    for col in reference.columns:
        p = psi(reference[col].values, current[col].values)
        k = ks_statistic(reference[col].values, current[col].values)
        feats.append(FeatureDrift(col, p, k, p > psi_threshold))
    return DriftReport(feats, psi_threshold)
