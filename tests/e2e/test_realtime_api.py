import pytest


def _to_payload(raw_record):
    return {
        "member_id": raw_record.member_id,
        "name": raw_record.name,
        "age": raw_record.age,
        "gender": raw_record.gender,
        "address": raw_record.address,
        "phone_number": raw_record.phone_number,
        "membership_type": raw_record.membership_type,
        "join_date": raw_record.join_date.isoformat() if raw_record.join_date else None,
        "last_visit_date": raw_record.last_visit_date.isoformat() if raw_record.last_visit_date else None,
        "favorite_exercise": raw_record.favorite_exercise,
        "avg_workout_duration_min": raw_record.avg_workout_duration_min,
        "avg_calories_burned": raw_record.avg_calories_burned,
        "total_weight_lifted_kg": raw_record.total_weight_lifted_kg,
        "visits_per_month": raw_record.visits_per_month,
    }


def test_health_endpoint_reports_model_run_name(realtime_api_client):
    response = realtime_api_client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_run_name"]


def test_predict_realtime_returns_rich_production_metadata(realtime_api_client, trained_environment):
    raw_record = trained_environment["test_raw_records"][0]

    response = realtime_api_client.post("/predict/realtime", json=_to_payload(raw_record))

    assert response.status_code == 200
    body = response.json()
    assert body["member_id"] == raw_record.member_id
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert body["churn_label"] in (0, 1)
    assert body["risk_level"] in ("low", "medium", "high")
    assert body["latency_ms"] >= 0
    assert body["request_id"]
    assert body["model_run_name"]
    assert body["predicted_at"]


def test_predict_realtime_generates_a_fresh_request_id_per_call(realtime_api_client, trained_environment):
    raw_record = trained_environment["test_raw_records"][0]
    payload = _to_payload(raw_record)

    first = realtime_api_client.post("/predict/realtime", json=payload).json()
    second = realtime_api_client.post("/predict/realtime", json=payload).json()

    assert first["request_id"] != second["request_id"]


def test_predict_realtime_matches_batch_api_for_the_same_record(realtime_api_client, batch_api_client, trained_environment):
    raw_record = trained_environment["test_raw_records"][1]
    payload = _to_payload(raw_record)

    realtime_result = realtime_api_client.post("/predict/realtime", json=payload).json()
    batch_result = batch_api_client.post("/predict", json=[payload]).json()[0]

    assert realtime_result["churn_probability"] == pytest.approx(batch_result["churn_probability"])
    assert realtime_result["churn_label"] == batch_result["churn_label"]
