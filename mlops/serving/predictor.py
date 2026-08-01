"""Load the Production model from the registry and score raw feature rows."""

from __future__ import annotations

from typing import Dict, List

import pandas as pd

from ..registry.model_registry import ModelRegistry


class Predictor:
    def __init__(self, registry: ModelRegistry, model_name: str) -> None:
        self.registry = registry
        self.model_name = model_name
        self.bundle = registry.load(model_name, stage="Production")
        self.version = registry.get_production(model_name)

    def predict_rows(self, rows: List[Dict[str, float]]) -> List[dict]:
        df = pd.DataFrame(rows)
        proba = self.bundle.predict_proba(df)
        return [{"churn_probability": round(float(p), 4),
                 "prediction": int(p >= 0.5)} for p in proba]

    def info(self) -> dict:
        v = self.version
        return {"model": self.model_name,
                "version": v.version if v else None,
                "stage": "Production",
                "metrics": v.metrics if v else {}}
