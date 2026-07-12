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


def test_health_endpoint_is_ok(batch_api_client):
    response = batch_api_client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_returns_one_prediction_per_record(batch_api_client, trained_environment):
    raw_records = trained_environment["test_raw_records"][:5]
    payload = [_to_payload(r) for r in raw_records]

    response = batch_api_client.post("/predict", json=payload)

    assert response.status_code == 200
    predictions = response.json()
    assert len(predictions) == len(raw_records)
    for pred in predictions:
        assert 0.0 <= pred["churn_probability"] <= 1.0
        assert pred["churn_label"] in (0, 1)
        assert pred["risk_level"] in ("low", "medium", "high")


def test_predict_handles_missing_optional_fields(batch_api_client):
    payload = [
        {
            "member_id": "missing-fields",
            "name": None,
            "age": None,
            "gender": None,
            "membership_type": None,
            "join_date": None,
            "last_visit_date": None,
            "favorite_exercise": None,
            "avg_workout_duration_min": None,
            "avg_calories_burned": None,
            "total_weight_lifted_kg": None,
            "visits_per_month": None,
        }
    ]

    response = batch_api_client.post("/predict", json=payload)

    assert response.status_code == 200
    assert len(response.json()) == 1


def test_predict_on_empty_batch_returns_empty_list(batch_api_client):
    response = batch_api_client.post("/predict", json=[])
    assert response.status_code == 200
    assert response.json() == []
