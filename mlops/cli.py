"""Command-line interface tying the platform together.

    python -m mlops.cli train        # train candidates, register best, promote
    python -m mlops.cli monitor      # score a batch + drifted batch, report drift
    python -m mlops.cli dashboard    # write an HTML dashboard
    python -m mlops.cli serve        # serve the Production model over HTTP
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .data import make_dataset, make_serving_batch, make_drifted_batch
from .training import ExperimentTracker, TrainingPipeline
from .registry import ModelRegistry
from .serving import Predictor
from .monitoring import detect_drift, PredictionMonitor
from . import viz


def _workspace(root: str):
    root = Path(root)
    return (ExperimentTracker(root / "mlruns"),
            ModelRegistry(root / "registry_store"))


def cmd_train(args) -> None:
    tracker, registry = _workspace(args.root)
    ds = make_dataset(n=args.n, seed=0)
    runs, _ = TrainingPipeline(tracker).run(ds.X, ds.y)
    for r in runs:
        print(f"{r.run_id} {r.params['model']:14s} "
              f"AUC={r.metrics['roc_auc']:.3f} F1={r.metrics['f1']:.3f}")
    best = tracker.best_run("roc_auc")
    mv = registry.register("churn", best.run_id, best.artifact_path, best.metrics)
    registry.transition_stage("churn", mv.version, "Production")
    print(f"Registered churn v{mv.version} ({best.params['model']}) -> Production")


def cmd_monitor(args) -> None:
    tracker, registry = _workspace(args.root)
    predictor = Predictor(registry, "churn")
    ref = make_serving_batch(n=400, seed=1)
    cur = make_drifted_batch(n=400, seed=2, drift=args.drift)
    report = detect_drift(ref, cur)
    print(f"Drift: {report.n_drifted}/{len(report.features)} features "
          f"(threshold {report.psi_threshold})")
    for f in report.features:
        flag = "DRIFT" if f.drifted else "ok"
        print(f"  {f.feature:22s} PSI={f.psi:.3f} KS={f.ks:.3f} [{flag}]")
    mon = PredictionMonitor(reference_mean=float(
        predictor.bundle.predict_proba(ref).mean()))
    mon.log(predictor.bundle.predict_proba(cur))
    print("Monitor:", mon.stats(), "ALERT" if mon.alert() else "stable")


def cmd_dashboard(args) -> None:
    tracker, registry = _workspace(args.root)
    runs = tracker.list_runs()
    best = tracker.best_run("roc_auc")
    predictor = Predictor(registry, "churn")
    ref = make_serving_batch(n=400, seed=1)
    cur = make_drifted_batch(n=400, seed=2, drift=args.drift)
    report = detect_drift(ref, cur)
    mon = PredictionMonitor(float(predictor.bundle.predict_proba(ref).mean()))
    mon.log(predictor.bundle.predict_proba(cur))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    viz.build_dashboard(runs, best, registry.list_versions("churn"),
                        report, mon.stats(), out)
    print("Wrote", out)


def cmd_serve(args) -> None:
    import uvicorn
    from .serving.api import create_app
    root = Path(args.root) / "registry_store"
    app = create_app(registry_root=str(root))
    print(f"Serving churn model from {root} on {args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="mlops")
    p.add_argument("--root", default="workspace")
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train"); t.add_argument("--n", type=int, default=4000)
    t.set_defaults(func=cmd_train)
    m = sub.add_parser("monitor"); m.add_argument("--drift", type=float, default=1.0)
    m.set_defaults(func=cmd_monitor)
    d = sub.add_parser("dashboard")
    d.add_argument("--drift", type=float, default=1.0)
    d.add_argument("--out", default="docs/dashboard.html")
    d.set_defaults(func=cmd_dashboard)
    s = sub.add_parser("serve")
    s.add_argument("--host", default="0.0.0.0")
    s.add_argument("--port", type=int, default=8000)
    s.set_defaults(func=cmd_serve)
    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
