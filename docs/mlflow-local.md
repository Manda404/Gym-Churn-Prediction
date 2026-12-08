# MLflow propre au projet

Chaque projet a son propre MLflow : les runs, les artefacts et le registre de
modèles de ce dépôt vivent **dans le dépôt**, jamais dans un dossier partagé
avec d'autres projets.

```text
churn_gym_mlops/
└── mlruns/            # ignoré par Git
    ├── mlflow.db      # runs, métriques, paramètres, registre de modèles
    └── artifacts/     # modèles, figures, fichiers loggés
```

Le dossier est créé au premier run. L'historique repart de zéro : les anciennes
expériences de `~/.mlflow` n'ont pas été migrées.

## Lancer l'interface

```bash
poetry run python scripts/start_mlflow_server.py
# UI : http://127.0.0.1:5001
```

Le port 5001 est réservé à ce projet pour ne jamais ouvrir l'interface d'un
autre projet par erreur. Le serveur tourne avec un seul worker (SQLite).

## Surcharges

| Variable | Effet |
|---|---|
| `MLFLOW_TRACKING_URI` | Logue vers un serveur explicite (ex. `databricks`) au lieu de `mlruns/`. |
| `MLFLOW_ARTIFACT_URI` | Emplacement des artefacts (ex. `s3://...`). |
| `MLFLOW_HOME` | Autre dossier local que `mlruns/`. |
| `MLFLOW_PORT` | Autre port pour l'interface. |

Aucune de ces variables n'est nécessaire en local.

## Sauvegarde

```bash
cp -R mlruns "mlruns-backup-$(date +%Y%m%d-%H%M%S)"
```

Arrêter le serveur avant la copie pour avoir une base SQLite cohérente.
