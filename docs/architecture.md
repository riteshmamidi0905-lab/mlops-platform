# Architecture

The platform is the **infrastructure around a model** — the parts that turn a
one-off `model.fit()` into something you can ship, version, serve, and trust.

```
 data ─► FeatureStore ─► TrainingPipeline ─► ExperimentTracker ─► ModelRegistry ─► Serving API
   │        (views)        (candidates +        (runs, params,      (versions +      (Production
   │                        eval)                metrics, artifact)  stages)          model)
   └───────────────────────────────────────────────────────────────────────────────────┘
                              Monitoring (data drift · prediction drift)  ◄── serving traffic
```

## Components

**Feature store** (`features/`) — named `FeatureView`s (feature list +
transform) shared by training and serving so the two never skew. `churn_v2`
adds engineered features (`charges_per_tenure`, `tickets_per_tenure`).

**Training pipeline** (`training/pipeline.py`) — fits the scaler on train only,
trains several candidate estimators (logreg / random forest / gradient
boosting), evaluates accuracy / F1 / ROC-AUC, and bundles scaler + view +
estimator into a single `ModelBundle` (no train/serve skew). Every candidate is
logged as a tracked run.

**Experiment tracker** (`training/experiment.py`) — a mini-MLflow: each run
persists params, metrics, and a serialized model artifact; runs are queryable
and the best-by-metric is selectable.

**Model registry** (`registry/`) — registers a run as a new **version** of a
named model and moves versions through stages
(`None → Staging → Production → Archived`). Promoting a version to Production
automatically archives the incumbent — there is always exactly one Production
model.

**Serving** (`serving/`) — a `Predictor` loads the Production bundle and scores
raw rows; the FastAPI app exposes `/predict`, `/model/info`, `/health`.

**Monitoring** (`monitoring/`) — `detect_drift` computes **PSI** and the **KS**
statistic per feature against a reference window; `PredictionMonitor` watches
the model's output distribution and **alerts** when the mean score shifts.

**CLI** (`cli.py`) — `train`, `monitor`, `dashboard` orchestrate the whole
lifecycle over a workspace directory.

## Design choices

- **No train/serve skew** — the scaler and feature view travel *with* the model
  inside `ModelBundle`, so serving applies identical transforms.
- **One Production model, always** — the registry enforces it on promotion.
- **Drift is measured, not guessed** — PSI + KS give per-feature numbers with a
  threshold, and the monitor turns score shift into an actionable alert.
- **Everything persists** — runs and the registry are on disk, so the CLI's
  `train` and later `serve`/`monitor` share state across processes.
