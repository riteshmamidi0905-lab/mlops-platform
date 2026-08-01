"""A minimal feature store: register feature views, materialize, and serve.

Mirrors the core idea of Feast/Tecton — a single source of feature definitions
shared by training and serving so the two never skew — without the infra.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List

import pandas as pd

from .transforms import add_engineered_features


def identity_transform(df: pd.DataFrame) -> pd.DataFrame:
    """Pass-through transform (named, so model bundles stay picklable)."""
    return df.copy()


@dataclass
class FeatureView:
    name: str
    features: List[str]
    transform: Callable[[pd.DataFrame], pd.DataFrame]


class FeatureStore:
    def __init__(self) -> None:
        self._views: Dict[str, FeatureView] = {}

    def register(self, view: FeatureView) -> None:
        self._views[view.name] = view

    def views(self) -> List[str]:
        return list(self._views)

    def get_features(self, view_name: str, raw: pd.DataFrame) -> pd.DataFrame:
        view = self._views[view_name]
        out = view.transform(raw)
        missing = [f for f in view.features if f not in out.columns]
        if missing:
            raise KeyError(f"feature view '{view_name}' missing {missing}")
        return out[view.features]


def default_store() -> FeatureStore:
    store = FeatureStore()
    base = ["tenure_months", "monthly_charges", "num_support_tickets",
            "usage_gb", "days_since_login"]
    store.register(FeatureView("churn_v1", base, identity_transform))
    store.register(FeatureView(
        "churn_v2", base + ["charges_per_tenure", "tickets_per_tenure"],
        add_engineered_features))
    return store
