"""Production monitoring: log predictions and watch the score distribution."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np


@dataclass
class PredictionMonitor:
    reference_mean: float
    _scores: List[float] = field(default_factory=list)

    def log(self, scores: np.ndarray) -> None:
        self._scores.extend(float(s) for s in np.asarray(scores).ravel())

    @property
    def n(self) -> int:
        return len(self._scores)

    def stats(self) -> Dict[str, float]:
        if not self._scores:
            return {"count": 0, "mean": 0.0, "std": 0.0, "positive_rate": 0.0}
        s = np.array(self._scores)
        return {
            "count": len(s),
            "mean": float(s.mean()),
            "std": float(s.std()),
            "positive_rate": float((s >= 0.5).mean()),
            "mean_shift": float(s.mean() - self.reference_mean),
        }

    def alert(self, shift_threshold: float = 0.1) -> bool:
        """True if the mean predicted score drifts from the reference."""
        if not self._scores:
            return False
        return bool(abs(np.mean(self._scores) - self.reference_mean) > shift_threshold)
