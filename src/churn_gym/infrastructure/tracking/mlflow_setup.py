import os
from pathlib import Path

import mlflow
from mlflow.tracking import MlflowClient

from churn_gym.infrastructure.logging.loguru_logger import LoguruLogger
from churn_gym.infrastructure.utils.exceptions import MLflowSetupError


class MLflowConfigurator:
    """
    Configure et initialise MLflow sur la plateforme partagée entre tous les
    projets locaux (voir docs/mlflow-plateforme-partagee.md).

    Le stockage (base SQLite + artefacts) vit hors de ce dépôt, dans le
    dossier utilisateur `~/.mlflow` (ou `MLFLOW_HOME` si défini) :

        MLFLOW_HOME=~/.mlflow
        MLFLOW_TRACKING_URI=sqlite:////Users/<user>/.mlflow/mlflow.db
        MLFLOW_ARTIFACT_URI=file:///Users/<user>/.mlflow/artifacts

    `MLFLOW_TRACKING_URI` / `MLFLOW_ARTIFACT_URI` peuvent surcharger ces
    valeurs par défaut (ex. bascule future vers un serveur distant, section 13
    de la note de référence).

    Responsabilité :
    - Résoudre l'URI de tracking et l'URI des artefacts (défauts partagés ou overrides)
    - Initialiser la connexion au backend MLflow
    - Déclencher les migrations si nécessaire
    """

    def __init__(self):
        self.logger = LoguruLogger()

        mlflow_home = Path(os.environ.get("MLFLOW_HOME", str(Path.home() / ".mlflow"))).expanduser()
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
