"""FastAPI model-serving app backed by the registry's Production model.

Production-shaped serving: a readiness probe distinct from liveness, opt-in
API-key auth on the scoring path, Prometheus metrics, structured request logs,
and a live prediction monitor so served scores feed drift detection without a
separate pipeline. The model bundle carries its own scaler + feature view, so
training/serving features never skew.
"""

from __future__ import annotations

from typing import Dict, List, Optional

from fastapi import Depends, FastAPI, HTTPException, Response
from pydantic import BaseModel

from ..registry.model_registry import ModelRegistry
from ..monitoring.monitor import PredictionMonitor
from .predictor import Predictor
from .security import require_api_key
from .observability import (
    setup_logging, metrics_middleware, render_metrics, record_predictions,
)


class PredictRequest(BaseModel):
    rows: List[Dict[str, float]]


def create_app(registry_root: str = "registry_store",
               model_name: str = "churn",
               reference_mean: float = 0.5) -> FastAPI:
    setup_logging()
    app = FastAPI(title="MLOps Model Serving", version="1.1.0")
    app.middleware("http")(metrics_middleware)
    registry = ModelRegistry(registry_root)
    monitor = PredictionMonitor(reference_mean=reference_mean)

    def _predictor() -> Predictor:
        try:
            return Predictor(registry, model_name)
        except KeyError as exc:
            raise HTTPException(503, f"no production model: {exc}")

    @app.get("/health")
    def health() -> dict:
        """Liveness — the process is up."""
        return {"status": "ok", "model": model_name}

    @app.get("/ready")
    def ready() -> dict:
        """Readiness — a Production model is registered and loadable."""
        prod = registry.get_production(model_name)
        if prod is None:
            raise HTTPException(503, "no Production model registered")
        return {"status": "ready", "model": model_name,
                "production_version": prod.version}

    @app.get("/model/info")
    def info() -> dict:
        return _predictor().info()

    @app.get("/metrics")
    def metrics():
        body, content_type = render_metrics()
        return Response(content=body, media_type=content_type)

    @app.get("/monitoring/predictions")
    def monitoring() -> dict:
        """Live served-score stats + a drift alert vs the reference mean."""
        return {"stats": monitor.stats(), "drift_alert": monitor.alert()}

    @app.post("/predict", dependencies=[Depends(require_api_key)])
    def predict(req: PredictRequest) -> dict:
        predictor = _predictor()
        preds = predictor.predict_rows(req.rows)
        scores = [p["churn_probability"] for p in preds]
        version = predictor.version.version if predictor.version else None
        monitor.log(scores)                       # feed the drift monitor
        record_predictions(scores, version)       # feed metrics
        return {"predictions": preds, "n": len(preds), "model_version": version}

    app.state.registry = registry
    app.state.monitor = monitor
    return app
