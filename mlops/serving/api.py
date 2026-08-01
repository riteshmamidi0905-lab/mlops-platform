"""FastAPI model-serving app backed by the registry's Production model."""

from __future__ import annotations

from typing import Dict, List

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from ..registry.model_registry import ModelRegistry
from .predictor import Predictor


class PredictRequest(BaseModel):
    rows: List[Dict[str, float]]


def create_app(registry_root: str = "registry_store",
               model_name: str = "churn") -> FastAPI:
    app = FastAPI(title="MLOps Model Serving", version="1.0.0")
    registry = ModelRegistry(registry_root)

    def _predictor() -> Predictor:
        try:
            return Predictor(registry, model_name)
        except KeyError as exc:
            raise HTTPException(503, f"no production model: {exc}")

    @app.get("/health")
    def health() -> dict:
        prod = registry.get_production(model_name)
        return {"status": "ok", "model": model_name,
                "production_version": prod.version if prod else None}

    @app.get("/model/info")
    def info() -> dict:
        return _predictor().info()

    @app.post("/predict")
    def predict(req: PredictRequest) -> dict:
        preds = _predictor().predict_rows(req.rows)
        return {"predictions": preds, "n": len(preds)}

    app.state.registry = registry
    return app
