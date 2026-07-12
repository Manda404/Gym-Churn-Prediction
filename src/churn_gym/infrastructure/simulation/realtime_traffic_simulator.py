from __future__ import annotations

import math
import random
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional, Union

import httpx
import pandas as pd

from churn_gym.domain.entities.raw_member_record import RawMemberRecord
from churn_gym.infrastructure.logging.loguru_logger import LoguruLogger


def _json_safe(value):
    # NaN/Infinity aren't valid JSON; httpx's encoder rejects them outright
    # (unlike Python's `json.dumps`, which non-compliantly allows NaN by
    # default). A missing raw field should be sent as JSON `null` anyway —
    # that's exactly what `RawMemberRecordSchema`'s `Optional[float] = None`
    # fields expect.
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


@dataclass
class SimulatedRequestResult:
    member_id: str
    sent_at: str
    client_latency_ms: float
    ground_truth_churn: Optional[int]
    churn_probability: Optional[float]
    churn_label: Optional[int]
    risk_level: Optional[str]
    threshold_used: Optional[float]
    model_run_name: Optional[str]
    server_latency_ms: Optional[float]
    request_id: Optional[str]
    http_status: Optional[int]
    error: Optional[str] = None


class RealtimeTrafficSimulator:
    """
    Replays a held-out split against a *running* real-time inference API
    (`presentation/realtime_api/app.py`), one record at a time, waiting a
    random delay between requests to simulate live traffic rather than a
    batch job. Every result — the API's response plus the ground-truth label
    the API itself never sees — is appended to a CSV "production log" as it
    arrives, for later drift/performance monitoring
    (`infrastructure/ml/metrics/drift_metrics.py`, `calibration_metrics.py`).

    A failed request (timeout, non-2xx, connection error) is logged with
    `error` set and the simulation continues — one bad request shouldn't take
    down a monitoring run, same as it wouldn't in a real production
    monitoring job.
    """

    def __init__(
        self,
        api_base_url: str,
        output_csv_path: Union[str, Path],
        min_delay_seconds: float = 1.0,
        max_delay_seconds: float = 30.0,
        timeout_seconds: float = 10.0,
        random_seed: Optional[int] = None,
    ):
        if min_delay_seconds < 0 or max_delay_seconds < min_delay_seconds:
            raise ValueError("Require 0 <= min_delay_seconds <= max_delay_seconds.")

        self.api_base_url = api_base_url.rstrip("/")
        self.output_csv_path = Path(output_csv_path)
        self.min_delay_seconds = min_delay_seconds
        self.max_delay_seconds = max_delay_seconds
        self.timeout_seconds = timeout_seconds
        self.rng = random.Random(random_seed)
        self.logger = LoguruLogger()
        self.output_csv_path.parent.mkdir(parents=True, exist_ok=True)

    def run(
        self,
        raw_records: List[RawMemberRecord],
        ground_truth: List[Optional[int]],
    ) -> pd.DataFrame:
        if len(raw_records) != len(ground_truth):
            raise ValueError("raw_records and ground_truth must be the same length.")

        results: List[SimulatedRequestResult] = []
        with httpx.Client(base_url=self.api_base_url, timeout=self.timeout_seconds) as client:
            for i, (record, truth) in enumerate(zip(raw_records, ground_truth)):
                if i > 0:
                    delay = self.rng.uniform(self.min_delay_seconds, self.max_delay_seconds)
                    self.logger.debug(f"Waiting {delay:.1f}s before next request")
                    time.sleep(delay)

                result = self._send_one(client, record, truth)
                results.append(result)
                self._append_to_csv(result)

                status = "OK" if result.error is None else f"ERROR: {result.error}"
                self.logger.info(
                    f"[{i + 1}/{len(raw_records)}] member_id={record.member_id} "
                    f"truth={truth} -> {status}"
                )

        return pd.DataFrame([asdict(r) for r in results])

    def _send_one(
        self, client: httpx.Client, record: RawMemberRecord, truth: Optional[int]
    ) -> SimulatedRequestResult:
        # _json_safe on every field, not just the numeric ones: pandas represents
        # ANY missing CSV cell as NaN, including string columns like `name`
        # (PandasCSVLoader reads it via `row.get("Name")` with no cast) — so a
        # blank Name cell arrives here as `float('nan')`, not `None`.
        payload = {
            "member_id": record.member_id,
            "name": _json_safe(record.name),
            "age": _json_safe(record.age),
            "gender": _json_safe(record.gender),
            "address": _json_safe(record.address),
            "phone_number": _json_safe(record.phone_number),
            "membership_type": _json_safe(record.membership_type),
            "join_date": record.join_date.isoformat() if record.join_date else None,
            "last_visit_date": record.last_visit_date.isoformat() if record.last_visit_date else None,
            "favorite_exercise": _json_safe(record.favorite_exercise),
            "avg_workout_duration_min": _json_safe(record.avg_workout_duration_min),
            "avg_calories_burned": _json_safe(record.avg_calories_burned),
            "total_weight_lifted_kg": _json_safe(record.total_weight_lifted_kg),
            "visits_per_month": _json_safe(record.visits_per_month),
        }

        sent_at = datetime.now(timezone.utc).isoformat()
        client_start = time.perf_counter()

        try:
            response = client.post("/predict/realtime", json=payload)
            client_latency_ms = (time.perf_counter() - client_start) * 1000
            response.raise_for_status()
            body = response.json()

            return SimulatedRequestResult(
                member_id=record.member_id,
                sent_at=sent_at,
                client_latency_ms=round(client_latency_ms, 3),
                ground_truth_churn=truth,
                churn_probability=body["churn_probability"],
                churn_label=body["churn_label"],
                risk_level=body["risk_level"],
                threshold_used=body["threshold_used"],
                model_run_name=body["model_run_name"],
                server_latency_ms=body["latency_ms"],
                request_id=body["request_id"],
                http_status=response.status_code,
            )
        except Exception as exc:
            client_latency_ms = (time.perf_counter() - client_start) * 1000
            self.logger.warning(f"Request failed for member_id={record.member_id}: {exc}")
            return SimulatedRequestResult(
                member_id=record.member_id,
                sent_at=sent_at,
                client_latency_ms=round(client_latency_ms, 3),
                ground_truth_churn=truth,
                churn_probability=None,
                churn_label=None,
                risk_level=None,
                threshold_used=None,
                model_run_name=None,
                server_latency_ms=None,
                request_id=None,
                http_status=getattr(getattr(exc, "response", None), "status_code", None),
                error=str(exc),
            )

    def _append_to_csv(self, result: SimulatedRequestResult) -> None:
        row_df = pd.DataFrame([asdict(result)])
        write_header = not self.output_csv_path.exists()
        row_df.to_csv(self.output_csv_path, mode="a", header=write_header, index=False)
