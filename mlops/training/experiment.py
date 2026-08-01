"""A lightweight experiment tracker (a mini-MLflow).

Each run gets a directory under the tracking root with params, metrics, and a
serialized model artifact. Runs are queryable and comparable, and the best run
by a metric can be selected for registration.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, List, Optional

import joblib


@dataclass
class Run:
    run_id: str
    name: str
    params: Dict[str, object] = field(default_factory=dict)
    metrics: Dict[str, float] = field(default_factory=dict)
    artifact_path: Optional[str] = None

    def as_dict(self) -> dict:
        return asdict(self)


class ExperimentTracker:
    def __init__(self, root: str | Path = "mlruns") -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._counter = len(list(self.root.glob("run_*")))

    def start_run(self, name: str) -> Run:
        self._counter += 1
        run_id = f"run_{self._counter:04d}"
        (self.root / run_id).mkdir(exist_ok=True)
        return Run(run_id=run_id, name=name)

    def log_model(self, run: Run, model) -> None:
        path = self.root / run.run_id / "model.joblib"
        joblib.dump(model, path)
        run.artifact_path = str(path)

    def save(self, run: Run) -> None:
        (self.root / run.run_id / "run.json").write_text(
            json.dumps(run.as_dict(), indent=2))

    def load_model(self, run_id: str):
        return joblib.load(self.root / run_id / "model.joblib")

    def list_runs(self) -> List[Run]:
        runs = []
        for d in sorted(self.root.glob("run_*")):
            f = d / "run.json"
            if f.exists():
                runs.append(Run(**json.loads(f.read_text())))
        return runs

    def best_run(self, metric: str, maximize: bool = True) -> Optional[Run]:
        runs = [r for r in self.list_runs() if metric in r.metrics]
        if not runs:
            return None
        return (max if maximize else min)(runs, key=lambda r: r.metrics[metric])
