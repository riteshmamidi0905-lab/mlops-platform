import numpy as np
import pandas as pd
import pytest

from mlops import (
    make_dataset, make_serving_batch, make_drifted_batch, FEATURES,
    default_store, ExperimentTracker, TrainingPipeline, ModelRegistry,
    Predictor, detect_drift, psi, ks_statistic, PredictionMonitor,
)


def test_dataset_shape_and_balance():
    ds = make_dataset(n=1000, seed=0)
    assert list(ds.X.columns) == FEATURES
    assert len(ds.X) == 1000
    assert 0.1 < ds.y.mean() < 0.8      # not degenerate


def test_feature_store_views():
    store = default_store()
    raw = make_serving_batch(n=10)
    v1 = store.get_features("churn_v1", raw)
    v2 = store.get_features("churn_v2", raw)
    assert v2.shape[1] > v1.shape[1]    # v2 adds engineered features
    assert "charges_per_tenure" in v2.columns


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    root = tmp_path_factory.mktemp("ws")
    tracker = ExperimentTracker(root / "mlruns")
    ds = make_dataset(n=2500, seed=0)
    runs, bundles = TrainingPipeline(tracker).run(ds.X, ds.y)
    return root, tracker, runs, bundles


def test_pipeline_trains_candidates(trained):
    _, tracker, runs, _ = trained
    assert len(runs) == 3
    for r in runs:
        assert r.metrics["roc_auc"] > 0.75
        assert r.artifact_path
    assert tracker.best_run("roc_auc") is not None


def test_experiment_tracker_persistence(trained):
    root, tracker, _, _ = trained
    reloaded = ExperimentTracker(root / "mlruns")
    assert len(reloaded.list_runs()) == 3


def test_registry_versions_and_promotion(trained):
    root, tracker, _, _ = trained
    reg = ModelRegistry(root / "registry_store")
    best = tracker.best_run("roc_auc")
    mv1 = reg.register("churn", best.run_id, best.artifact_path, best.metrics)
    assert mv1.version == 1 and mv1.stage == "None"
    reg.transition_stage("churn", 1, "Production")
    assert reg.get_production("churn").version == 1
    # a second version promoted to Production archives the first
    mv2 = reg.register("churn", best.run_id, best.artifact_path, best.metrics)
    reg.transition_stage("churn", mv2.version, "Production")
    assert reg.get_production("churn").version == 2
    stages = {v.version: v.stage for v in reg.list_versions("churn")}
    assert stages[1] == "Archived" and stages[2] == "Production"


def test_predictor_serves_production(trained):
    root, tracker, _, _ = trained
    reg = ModelRegistry(root / "registry_store")
    best = tracker.best_run("roc_auc")
    if reg.get_production("churn") is None:
        mv = reg.register("churn", best.run_id, best.artifact_path, best.metrics)
        reg.transition_stage("churn", mv.version, "Production")
    pred = Predictor(reg, "churn")
    rows = make_serving_batch(n=5).to_dict("records")
    out = pred.predict_rows(rows)
    assert len(out) == 5
    assert all(0 <= o["churn_probability"] <= 1 for o in out)
    assert pred.info()["stage"] == "Production"


def test_psi_and_ks_detect_shift():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 2000)
    same = rng.normal(0, 1, 2000)
    shifted = rng.normal(2, 1, 2000)
    assert psi(a, shifted) > psi(a, same)
    assert ks_statistic(a, shifted) > ks_statistic(a, same)


def test_detect_drift_flags_drifted_batch():
    ref = make_serving_batch(n=600, seed=1)
    drifted = make_drifted_batch(n=600, seed=2, drift=1.5)
    report = detect_drift(ref, drifted)
    assert report.any_drift
    assert report.n_drifted >= 2


def test_prediction_monitor_alerts_on_shift():
    mon = PredictionMonitor(reference_mean=0.2)
    mon.log(np.full(100, 0.6))
    assert mon.stats()["count"] == 100
    assert mon.alert(shift_threshold=0.1)


def test_serving_api_end_to_end(tmp_path):
    from fastapi.testclient import TestClient
    from mlops.serving.api import create_app
    # set up a registry with a production model
    tracker = ExperimentTracker(tmp_path / "mlruns")
    ds = make_dataset(n=1500, seed=0)
    TrainingPipeline(tracker).run(ds.X, ds.y, candidates=["logreg"])
    reg = ModelRegistry(tmp_path / "registry_store")
    best = tracker.best_run("roc_auc")
    mv = reg.register("churn", best.run_id, best.artifact_path, best.metrics)
    reg.transition_stage("churn", mv.version, "Production")

    app = create_app(registry_root=str(tmp_path / "registry_store"))
    c = TestClient(app)
    assert c.get("/health").json()["status"] == "ok"           # liveness
    assert c.get("/ready").json()["production_version"] == 1    # readiness
    rows = make_serving_batch(n=3).to_dict("records")
    r = c.post("/predict", json={"rows": rows})
    assert r.status_code == 200 and r.json()["n"] == 3
    assert r.json()["model_version"] == 1                       # version in response

    # live prediction monitoring is fed by /predict
    mon = c.get("/monitoring/predictions").json()
    assert mon["stats"]["count"] == 3

    # metrics endpoint exposes telemetry
    assert c.get("/metrics").status_code == 200


def test_serving_readiness_503_without_production_model(tmp_path):
    from fastapi.testclient import TestClient
    from mlops.serving.api import create_app
    app = create_app(registry_root=str(tmp_path / "empty_registry"))
    c = TestClient(app)
    assert c.get("/health").status_code == 200      # process is live
    assert c.get("/ready").status_code == 503        # but not ready


def test_serving_api_key_auth(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from mlops.serving.api import create_app
    tracker = ExperimentTracker(tmp_path / "mlruns")
    ds = make_dataset(n=1200, seed=0)
    TrainingPipeline(tracker).run(ds.X, ds.y, candidates=["logreg"])
    reg = ModelRegistry(tmp_path / "registry_store")
    best = tracker.best_run("roc_auc")
    mv = reg.register("churn", best.run_id, best.artifact_path, best.metrics)
    reg.transition_stage("churn", mv.version, "Production")

    monkeypatch.setenv("MLOPS_API_KEYS", "secret")
    c = TestClient(create_app(registry_root=str(tmp_path / "registry_store")))
    rows = make_serving_batch(n=2).to_dict("records")
    assert c.post("/predict", json={"rows": rows}).status_code == 401
    assert c.post("/predict", json={"rows": rows},
                  headers={"X-API-Key": "secret"}).status_code == 200
