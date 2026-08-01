"""Training pipeline: preprocess → train candidates → evaluate → log best.

Bundles the scaler + feature view + fitted estimator into a single
`ModelBundle` so serving applies the exact same transforms (no train/serve
skew). Trains several candidate estimators and logs each as a tracked run.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

from ..features.store import FeatureStore, default_store
from ..features.transforms import fit_scaler, apply_scaler, StandardScalerStats
from .experiment import ExperimentTracker, Run


@dataclass
class ModelBundle:
    """Everything needed to score raw rows: view + scaler + estimator."""
    feature_view: str
    features: List[str]
    scaler: StandardScalerStats
    estimator: object
    store: FeatureStore

    def predict_proba(self, raw: pd.DataFrame) -> np.ndarray:
        X = self.store.get_features(self.feature_view, raw)
        Xs = apply_scaler(X, self.scaler)
        return self.estimator.predict_proba(Xs)[:, 1]

    def predict(self, raw: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(raw) >= threshold).astype(int)


_CANDIDATES = {
    "logreg": lambda: LogisticRegression(max_iter=1000, C=1.0),
    "random_forest": lambda: RandomForestClassifier(n_estimators=200,
                                                    random_state=0),
    "grad_boost": lambda: GradientBoostingClassifier(random_state=0),
}


def _evaluate(est, Xte, yte) -> Dict[str, float]:
    proba = est.predict_proba(Xte)[:, 1]
    pred = (proba >= 0.5).astype(int)
    return {
        "accuracy": float(accuracy_score(yte, pred)),
        "f1": float(f1_score(yte, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(yte, proba)),
    }


class TrainingPipeline:
    def __init__(self, tracker: ExperimentTracker,
                 store: FeatureStore | None = None,
                 feature_view: str = "churn_v2") -> None:
        self.tracker = tracker
        self.store = store or default_store()
        self.feature_view = feature_view

    def run(self, X_raw: pd.DataFrame, y: np.ndarray,
            candidates: List[str] | None = None, seed: int = 0
            ) -> Tuple[List[Run], Dict[str, ModelBundle]]:
        X = self.store.get_features(self.feature_view, X_raw)
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25,
                                              random_state=seed, stratify=y)
        scaler = fit_scaler(Xtr)
        Xtr_s, Xte_s = apply_scaler(Xtr, scaler), apply_scaler(Xte, scaler)

        runs: List[Run] = []
        bundles: Dict[str, ModelBundle] = {}
        for name in (candidates or list(_CANDIDATES)):
            est = _CANDIDATES[name]()
            est.fit(Xtr_s, ytr)
            metrics = _evaluate(est, Xte_s, yte)
            bundle = ModelBundle(self.feature_view, list(X.columns), scaler,
                                 est, self.store)
            run = self.tracker.start_run(name)
            run.params = {"model": name, "feature_view": self.feature_view,
                          "n_train": int(len(ytr))}
            run.metrics = metrics
            self.tracker.log_model(run, bundle)
            self.tracker.save(run)
            runs.append(run)
            bundles[run.run_id] = bundle
        return runs, bundles
