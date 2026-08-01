"""Synthetic tabular data for a churn-style binary classification task.

Deterministic and offline. `make_dataset` builds a labelled training set;
`make_serving_batch` and `make_drifted_batch` produce inference-time data —
the latter with a controlled covariate shift so the drift monitor has something
real to detect.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import pandas as pd

FEATURES: List[str] = [
    "tenure_months", "monthly_charges", "num_support_tickets",
    "usage_gb", "days_since_login",
]


def _sample(n: int, rng, drift: float = 0.0) -> pd.DataFrame:
    return pd.DataFrame({
        "tenure_months": np.clip(rng.normal(24 + 6 * drift, 12, n), 0, 72),
        "monthly_charges": np.clip(rng.normal(70 + 15 * drift, 25, n), 10, 200),
        "num_support_tickets": np.clip(
            rng.poisson(2 + 2 * drift, n), 0, 20).astype(float),
        "usage_gb": np.clip(rng.normal(50 - 10 * drift, 20, n), 0, 200),
        "days_since_login": np.clip(
            rng.exponential(7 + 10 * drift, n), 0, 90),
    })


def _label(df: pd.DataFrame, rng) -> np.ndarray:
    # Standardised, strongly-weighted contributions so the task is learnable
    # (AUC ~0.9) yet still noisy. Churn rises with tickets, charges, and days
    # since login; falls with tenure and usage.
    z = (-0.9
         + 1.4 * (df["num_support_tickets"] - 2) / 2.0
         + 1.2 * (df["monthly_charges"] - 70) / 25.0
         + 1.3 * (df["days_since_login"] - 7) / 8.0
         - 1.3 * (df["tenure_months"] - 24) / 12.0
         - 0.8 * (df["usage_gb"] - 50) / 20.0)
    p = 1 / (1 + np.exp(-z))
    return (rng.random(len(df)) < p).astype(int)


@dataclass
class Dataset:
    X: pd.DataFrame
    y: np.ndarray


def make_dataset(n: int = 4000, seed: int = 0) -> Dataset:
    rng = np.random.default_rng(seed)
    X = _sample(n, rng)
    y = _label(X, rng)
    return Dataset(X[FEATURES], y)


def make_serving_batch(n: int = 500, seed: int = 1) -> pd.DataFrame:
    return _sample(n, np.random.default_rng(seed))[FEATURES]


def make_drifted_batch(n: int = 500, seed: int = 2, drift: float = 1.0
                       ) -> pd.DataFrame:
    return _sample(n, np.random.default_rng(seed), drift=drift)[FEATURES]
