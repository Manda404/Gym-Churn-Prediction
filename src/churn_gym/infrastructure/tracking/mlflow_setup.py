import os
from pathlib import Path

import mlflow
from mlflow.tracking import MlflowClient

from churn_gym.infrastructure.logging.loguru_logger import LoguruLogger
from churn_gym.infrastructure.utils.exceptions import MLflowSetupError
from churn_gym.infrastructure.utils.root_finder import get_repository_root


class MLflowConfigurator:
    """
    Configure et initialise MLflow avec un stockage propre à ce projet
    (voir docs/mlflow-local.md).

    Le stockage (base SQLite + artefacts) vit dans le dépôt, sous `mlruns/`
    (ignoré par Git), ou sous `MLFLOW_HOME` si défini :

        <projet>/mlruns/mlflow.db
        <projet>/mlruns/artifacts

    `MLFLOW_TRACKING_URI` / `MLFLOW_ARTIFACT_URI` peuvent surcharger ces
    valeurs par défaut (ex. bascule vers un serveur distant ou Databricks).

    Responsabilité :
    - Résoudre l'URI de tracking et l'URI des artefacts (défauts partagés ou overrides)
    - Initialiser la connexion au backend MLflow
    - Déclencher les migrations si nécessaire
    """

    def __init__(self):
        self.logger = LoguruLogger()

        mlflow_home = Path(
            os.environ.get("MLFLOW_HOME", str(get_repository_root() / "mlruns"))
        ).expanduser()
        default_database = mlflow_home / "mlflow.db"
        default_artifacts = mlflow_home / "artifacts"

        self.tracking_uri = os.environ.get(
            "MLFLOW_TRACKING_URI", f"sqlite:///{default_database.resolve()}"
        )
        self.artifact_uri = os.environ.get(
            "MLFLOW_ARTIFACT_URI", default_artifacts.resolve().as_uri()
        )
        self.mlflow_home = mlflow_home

        self.logger.debug(f"MLFLOW_TRACKING_URI = {self.tracking_uri}")
        self.logger.debug(f"MLFLOW_ARTIFACT_URI = {self.artifact_uri}")

    def configure(self) -> tuple[MlflowClient, str]:
        """
        Initialise MLflow et retourne :
        - le client MLflow
        - l'artifact_location normalisée

        Raises
        ------
        MLflowSetupError
            Si MLflow ne peut pas être initialisé correctement.
        """
        try:
            self.logger.info("Initialisation de MLflow")
            mlflow.set_tracking_uri(self.tracking_uri)

            artifact_uri = self.artifact_uri
            if not artifact_uri.startswith(("file:", "http", "s3", "gs")):
                artifact_uri = f"file:{os.path.abspath(artifact_uri)}"

            self.logger.info(f"Artifact URI normalisée : {artifact_uri}")

            client = MlflowClient(tracking_uri=self.tracking_uri)

            # Test réel de connexion (déclenche migrations Alembic)
            self.logger.info("Test de connexion MLflow (search_experiments)")
            client.search_experiments()

            self.logger.info("MLflow configuré avec succès")
            return client, artifact_uri

        except Exception as exc:
            self.logger.error("Échec de l'initialisation MLflow")
            raise MLflowSetupError(
                "Impossible d'initialiser MLflow (backend ou migrations invalides)."
            ) from exc
