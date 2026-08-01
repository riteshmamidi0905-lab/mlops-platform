"""A model registry with versions and stage transitions.

Register a tracked run as a new version of a named model, then promote versions
through stages (None → Staging → Production → Archived). Serving always asks
the registry for the current Production version — the same contract as the
MLflow Model Registry.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Dict, List, Optional

import joblib

STAGES = ("None", "Staging", "Production", "Archived")


@dataclass
class ModelVersion:
    name: str
    version: int
    run_id: str
    stage: str
    metrics: Dict[str, float] = field(default_factory=dict)
    artifact_path: str = ""

    def as_dict(self) -> dict:
        return asdict(self)


class ModelRegistry:
    def __init__(self, root: str | Path = "registry_store") -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._index = self.root / "index.json"
        self._models: Dict[str, List[ModelVersion]] = {}
        if self._index.exists():
            data = json.loads(self._index.read_text())
            for name, versions in data.items():
                self._models[name] = [ModelVersion(**v) for v in versions]

    def _persist(self) -> None:
        self._index.write_text(json.dumps(
            {n: [v.as_dict() for v in vs] for n, vs in self._models.items()},
            indent=2))

    def register(self, name: str, run_id: str, model_artifact: str,
                 metrics: Dict[str, float]) -> ModelVersion:
        versions = self._models.setdefault(name, [])
        version = len(versions) + 1
        dest = self.root / f"{name}_v{version}.joblib"
        shutil.copyfile(model_artifact, dest)
        mv = ModelVersion(name, version, run_id, "None", dict(metrics), str(dest))
        versions.append(mv)
        self._persist()
        return mv

    def transition_stage(self, name: str, version: int, stage: str
                         ) -> ModelVersion:
        if stage not in STAGES:
            raise ValueError(f"stage must be one of {STAGES}")
        target = self._get(name, version)
        # only one Production version at a time — archive the incumbent
        if stage == "Production":
            for v in self._models[name]:
                if v.stage == "Production" and v.version != version:
                    v.stage = "Archived"
        target.stage = stage
        self._persist()
        return target

    def _get(self, name: str, version: int) -> ModelVersion:
        for v in self._models.get(name, []):
            if v.version == version:
                return v
        raise KeyError(f"{name} v{version} not found")

    def list_versions(self, name: str) -> List[ModelVersion]:
        return list(self._models.get(name, []))

    def get_production(self, name: str) -> Optional[ModelVersion]:
        return next((v for v in self._models.get(name, [])
                     if v.stage == "Production"), None)

    def load(self, name: str, stage: str = "Production"):
        mv = next((v for v in self._models.get(name, []) if v.stage == stage), None)
        if mv is None:
            raise KeyError(f"no {stage} version of '{name}'")
        return joblib.load(mv.artifact_path)
