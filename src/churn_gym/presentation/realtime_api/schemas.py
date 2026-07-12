from datetime import datetime

from pydantic import BaseModel


class RealtimePredictionResponseSchema(BaseModel):
    """
    Response contract for `POST /predict/realtime` — a churn probability
    plus the production-style metadata every real serving system logs
    alongside a prediction, not just the bare number.
    """

    request_id: str
    member_id: str
    churn_probability: float
    churn_label: int
    risk_level: str
    threshold_used: float
    model_run_name: str
    latency_ms: float
    predicted_at: datetime
