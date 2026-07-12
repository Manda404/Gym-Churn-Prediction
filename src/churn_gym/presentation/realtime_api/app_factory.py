from fastapi import FastAPI


def create_realtime_app() -> FastAPI:
    """
    Factory for the real-time inference API.

    Deliberately a **separate app** from `presentation/api/fastapi_app.py`'s
    batch endpoint, not an extra route bolted onto it: the two serve
    different contracts (batch list-in/list-out vs. single-record-in/
    rich-response-out with serving metadata) and are meant to be run,
    versioned, and scaled independently.
    """

    app = FastAPI(
        title="Gym Churn — Real-Time Inference API",
        description=(
            "Single-record, low-latency churn scoring endpoint. Built to be "
            "driven by RealtimeTrafficSimulator "
            "(infrastructure/simulation/realtime_traffic_simulator.py) — see "
            "notebooks/09_realtime_prediction_simulation.ipynb for a full "
            "simulated-traffic run against a held-out test split."
        ),
        version="1.0.0",
        openapi_tags=[
            {"name": "health", "description": "Liveness/readiness probe."},
            {
                "name": "realtime-prediction",
                "description": (
                    "Single-record churn scoring with production-style serving "
                    "metadata: request id, model version, server-side latency, "
                    "timestamp."
                ),
            },
        ],
    )

    return app
