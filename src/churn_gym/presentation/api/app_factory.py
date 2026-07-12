from fastapi import FastAPI


def create_app() -> FastAPI:
    """
    Factory de création de l'application FastAPI.

    Centralise :
    - metadata OpenAPI
    - versioning
    - ownership
    - tags globaux

    Cette fonction ne doit contenir AUCUNE logique métier.
    """

    app = FastAPI(
        title="Gym Churn Prediction API",
        description=(
            "API de prédiction du churn pour des membres de salle de sport. "
            "Pipeline ML basé sur une Clean Architecture : preprocessing robuste, "
            "feature engineering métier, modèle CatBoost et décision par seuil."
        ),
        version="1.0.0",
        contact={
            "name": "Manda Surel",
            "url": "https://github.com/Manda404",
        },
        openapi_tags=[
            {
                "name": "health",
                "description": (
                    "Endpoints de supervision, monitoring et readiness "
                    "(Kubernetes-friendly)."
                ),
            },
            {
                "name": "prediction",
                "description": (
                    "Prédictions de churn en batch à partir de données membres, "
                    "avec probabilité, label binaire et niveau de risque."
                ),
            },
        ],
    )

    return app
