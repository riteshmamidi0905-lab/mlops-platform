"""Feature transforms applied consistently at train and serve time."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np
import pandas as pd


@dataclass
class StandardScalerStats:
    means: Dict[str, float] = field(default_factory=dict)
    stds: Dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {"means": self.means, "stds": self.stds}

    @classmethod
    def from_dict(cls, d: dict) -> "StandardScalerStats":
        return cls(means=d["means"], stds=d["stds"])


def fit_scaler(df: pd.DataFrame) -> StandardScalerStats:
    return StandardScalerStats(
        means={c: float(df[c].mean()) for c in df.columns},
        stds={c: float(df[c].std() or 1.0) for c in df.columns},
    )


def apply_scaler(df: pd.DataFrame, stats: StandardScalerStats) -> pd.DataFrame:
    out = df.copy()
    for c in df.columns:
        out[c] = (df[c] - stats.means[c]) / stats.stds[c]
    return out


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derived features that add signal — computed identically at serve time."""
    out = df.copy()
    out["charges_per_tenure"] = df["monthly_charges"] / (df["tenure_months"] + 1)
    out["tickets_per_tenure"] = df["num_support_tickets"] / (df["tenure_months"] + 1)
    return out
