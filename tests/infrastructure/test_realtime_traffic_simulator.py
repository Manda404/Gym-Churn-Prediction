import json
from datetime import date

import httpx
import pytest
from churn_gym.domain.entities.raw_member_record import RawMemberRecord
from churn_gym.infrastructure.simulation import realtime_traffic_simulator as rts
from churn_gym.infrastructure.simulation.realtime_traffic_simulator import (
    RealtimeTrafficSimulator,
    _json_safe,
)


def make_record(member_id="1", **overrides) -> RawMemberRecord:
    defaults = dict(
        member_id=member_id,
        name="Alice",
        age=30.0,
        gender="Female",
        address=None,
        phone_number=None,
        membership_type="Monthly",
        join_date=date(2025, 1, 1),
        last_visit_date=date(2026, 1, 1),
        favorite_exercise="Squats",
        avg_workout_duration_min=45.0,
        avg_calories_burned=400.0,
        total_weight_lifted_kg=1000.0,
        visits_per_month=12.0,
        churn=None,
    )
    defaults.update(overrides)
    return RawMemberRecord(**defaults)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_json_safe_converts_non_finite_floats_to_none(value):
    assert _json_safe(value) is None


@pytest.mark.parametrize("value", [1.5, 0, "text", None])
def test_json_safe_passes_through_ordinary_values(value):
    assert _json_safe(value) == value


def test_negative_min_delay_raises(tmp_path):
    with pytest.raises(ValueError):
        RealtimeTrafficSimulator(
            api_base_url="http://x", output_csv_path=tmp_path / "out.csv", min_delay_seconds=-1
        )


def test_max_delay_below_min_delay_raises(tmp_path):
    with pytest.raises(ValueError):
        RealtimeTrafficSimulator(
            api_base_url="http://x",
            output_csv_path=tmp_path / "out.csv",
            min_delay_seconds=5,
            max_delay_seconds=1,
        )


def test_mismatched_lengths_raise(tmp_path):
    simulator = RealtimeTrafficSimulator(
        api_base_url="http://x", output_csv_path=tmp_path / "out.csv", min_delay_seconds=0, max_delay_seconds=0
    )
    with pytest.raises(ValueError):
        simulator.run([make_record()], ground_truth=[0, 1])


def _patch_transport(monkeypatch, handler):
    transport = httpx.MockTransport(handler)
    real_client = httpx.Client

    def fake_client(*args, **kwargs):
        kwargs["transport"] = transport
        return real_client(*args, **kwargs)

    monkeypatch.setattr(rts.httpx, "Client", fake_client)


def test_run_writes_csv_with_one_row_per_request_and_sends_nan_as_null(tmp_path, monkeypatch):
    captured_bodies = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        captured_bodies.append(body)
        return httpx.Response(
            200,
            json={
                "request_id": "req-1",
                "member_id": body["member_id"],
                "churn_probability": 0.42,
                "churn_label": 0,
                "risk_level": "low",
                "threshold_used": 0.5,
                "model_run_name": "test_model",
                "latency_ms": 3.2,
                "predicted_at": "2026-01-01T00:00:00Z",
            },
        )

    _patch_transport(monkeypatch, handler)

    out_csv = tmp_path / "sub" / "out.csv"
    simulator = RealtimeTrafficSimulator(
        api_base_url="http://testserver",
        output_csv_path=out_csv,
        min_delay_seconds=0,
        max_delay_seconds=0,
        random_seed=42,
    )
    records = [make_record("1", name=float("nan"), age=float("nan")), make_record("2")]
    result_df = simulator.run(records, ground_truth=[1, 0])

    assert len(result_df) == 2
    assert out_csv.exists()
    assert result_df["error"].isna().all()
    assert list(result_df["churn_probability"]) == [0.42, 0.42]

    # NaN fields must cross the wire as JSON null, not be rejected/serialized as NaN.
    assert captured_bodies[0]["name"] is None
    assert captured_bodies[0]["age"] is None


def test_run_records_error_without_stopping_the_whole_batch(tmp_path, monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"detail": "boom"})

    _patch_transport(monkeypatch, handler)

    simulator = RealtimeTrafficSimulator(
        api_base_url="http://testserver",
        output_csv_path=tmp_path / "out.csv",
        min_delay_seconds=0,
        max_delay_seconds=0,
    )
    result_df = simulator.run([make_record("1")], ground_truth=[1])

    assert len(result_df) == 1
    assert result_df.loc[0, "error"] is not None
    assert result_df.loc[0, "churn_probability"] is None
