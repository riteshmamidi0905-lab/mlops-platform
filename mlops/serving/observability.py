"""Serving observability: structured logs + Prometheus metrics for predictions.

A model server's telemetry is different from a generic web app's: alongside
request rate and latency you want the *prediction* signal — how many rows were
scored, the served-score distribution (the early-warning for drift), and which
model version produced them. This module records all of that and exposes it at
`/metrics` (Prometheus when installed, JSON otherwise), so Grafana or a drift
job can watch the live model without extra plumbing.
"""

from __future__ import annotations

import json
import logging
import sys
import time
from threading import Lock
from typing import List

try:
    from prometheus_client import (  # type: ignore
        Counter, Histogram, Gauge, CONTENT_TYPE_LATEST, generate_latest)
    _PROM = True
except Exception:  # pragma: no cover - optional dependency
    _PROM = False
    CONTENT_TYPE_LATEST = "text/plain; version=0.0.4; charset=utf-8"


class _JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {"ts": round(record.created, 3), "level": record.levelname,
                   "logger": record.name, "msg": record.getMessage()}
        for key in ("method", "path", "status", "latency_ms", "rows",
                    "model_version"):
            if hasattr(record, key):
                payload[key] = getattr(record, key)
        return json.dumps(payload)


def setup_logging(level: str = "INFO") -> logging.Logger:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(_JsonFormatter())
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level)
    return logging.getLogger("mlops")


log = logging.getLogger("mlops")


if _PROM:
    REQUESTS = Counter("mlops_requests_total", "HTTP requests",
                       ["method", "path", "status"])
    LATENCY = Histogram("mlops_request_latency_seconds", "Request latency", ["path"])
    PREDICTIONS = Counter("mlops_predictions_total", "Rows scored")
    SCORE = Histogram("mlops_prediction_score", "Served score distribution",
                      buckets=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0))
    MODEL_VERSION = Gauge("mlops_model_version", "Serving model version")


class _Fallback:
    def __init__(self) -> None:
        self.requests = {}
        self.latency_ms: List[float] = []
        self.predictions = 0
        self.scores: List[float] = []
        self._lock = Lock()

    def request(self, method, path, status, latency_ms):
        with self._lock:
            k = f"{method} {path} {status}"
            self.requests[k] = self.requests.get(k, 0) + 1
            self.latency_ms.append(latency_ms)
            self.latency_ms = self.latency_ms[-1000:]

    def prediction(self, scores):
        with self._lock:
            self.predictions += len(scores)
            self.scores.extend(scores)
            self.scores = self.scores[-2000:]


_fb = _Fallback()


def record_request(method, path, status, latency_ms):
    if _PROM:
        REQUESTS.labels(method, path, str(status)).inc()
        LATENCY.labels(path).observe(latency_ms / 1000.0)
    else:
        _fb.request(method, path, status, latency_ms)


def record_predictions(scores: List[float], model_version: int | None):
    if _PROM:
        PREDICTIONS.inc(len(scores))
        for s in scores:
            SCORE.observe(s)
        if model_version is not None:
            MODEL_VERSION.set(model_version)
    else:
        _fb.prediction(scores)


def render_metrics():
    if _PROM:
        return generate_latest(), CONTENT_TYPE_LATEST
    lat = sorted(_fb.latency_ms)
    p95 = lat[int(len(lat) * 0.95)] if lat else 0.0
    scores = _fb.scores
    body = {
        "requests": _fb.requests,
        "predictions_total": _fb.predictions,
        "latency_ms": {"count": len(lat),
                       "avg": round(sum(lat) / len(lat), 2) if lat else 0.0,
                       "p95": round(p95, 2)},
        "served_score": {"count": len(scores),
                         "mean": round(sum(scores) / len(scores), 4) if scores else 0.0,
                         "positive_rate": round(sum(s >= 0.5 for s in scores) / len(scores), 4) if scores else 0.0},
    }
    return json.dumps(body, indent=2), "application/json"


async def metrics_middleware(request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    latency_ms = (time.perf_counter() - start) * 1000.0
    path = request.scope.get("route").path if request.scope.get("route") else request.url.path
    record_request(request.method, path, response.status_code, latency_ms)
    log.info("request", extra={"method": request.method, "path": path,
                               "status": response.status_code,
                               "latency_ms": round(latency_ms, 2)})
    response.headers["X-Response-Time-ms"] = f"{latency_ms:.1f}"
    return response
