# src/churn_gym/domain/services/threshold_service.py
from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class ThresholdConfig:
    threshold: float = 0.5
    medium_risk: float = 0.35   # e.g. 0.35 to 0.5
    high_risk: float = 0.7      # e.g. >= 0.7 (independent of the decision threshold)


class ThresholdService:
    """
    Converts a probability into:
    - a binary label, via a decision threshold
    - a risk level (low/medium/high)
    - the threshold that was used, for traceability
    """

    def __init__(self, config: ThresholdConfig):
        self.config = config

    def to_decision(self, p: float) -> Tuple[int, str, float]:
        label = 1 if p >= self.config.threshold else 0

        if p >= self.config.high_risk:
            risk = "high"
        elif p >= self.config.medium_risk:
            risk = "medium"
        else:
            risk = "low"

        return label, risk, self.config.threshold
