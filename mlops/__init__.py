"""mlops — an end-to-end ML platform in one package.

Feature store, experiment tracking, a training pipeline, a model registry with
stage promotion, a FastAPI serving layer, and data-drift + prediction
monitoring — the infrastructure around a model, not just the model.
"""

from .data import (
    make_dataset, make_serving_batch, make_drifted_batch, Dataset, FEATURES,
)
from .features import FeatureStore, default_store
from .training import ExperimentTracker, TrainingPipeline, ModelBundle, Run
from .registry import ModelRegistry, ModelVersion, STAGES
from .serving import Predictor
from .monitoring import detect_drift, psi, ks_statistic, PredictionMonitor

__all__ = [
    "make_dataset", "make_serving_batch", "make_drifted_batch", "Dataset", "FEATURES",
    "FeatureStore", "default_store",
    "ExperimentTracker", "TrainingPipeline", "ModelBundle", "Run",
    "ModelRegistry", "ModelVersion", "STAGES",
    "Predictor",
    "detect_drift", "psi", "ks_statistic", "PredictionMonitor",
]
__version__ = "1.0.0"
