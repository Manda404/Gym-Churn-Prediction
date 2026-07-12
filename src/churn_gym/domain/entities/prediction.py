from dataclasses import dataclass


@dataclass(frozen=True)
class Prediction:
    """
    A final churn prediction, combining the model's raw output with the
    business decision (label, risk level, threshold used).
    """

    churn_probability: float
    churn_label: int          # 0 = not churned, 1 = churned
    risk_level: str           # low / medium / high
    threshold_used: float
