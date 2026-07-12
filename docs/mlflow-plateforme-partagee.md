# MLflow partagé entre tous les projets locaux

> Note de référence permanente — dernière vérification : 12 juillet 2026.

## 1. Objectif

Cette note explique comment utiliser une seule plateforme MLflow pour plusieurs
projets Machine Learning locaux.

La règle fondamentale est la suivante :

> La base MLflow et les artefacts ne doivent pas être stockés dans un dépôt de
> projet. Ils doivent être stockés dans un emplacement partagé et indépendant
> des dépôts Git.

Grâce à cette architecture, une seule interface permet de consulter les
expériences, runs et modèles de tous les projets : diabète, risque crédit,
classification d'images ou tout futur projet.

## 2. Architecture retenue

Le stockage partagé se trouve dans le dossier utilisateur macOS :

```text
/Users/surelmanda/.mlflow/
├── mlflow.db
└── artifacts/
```

Rôle de chaque élément :

- `mlflow.db` est la base SQLite centrale. Elle contient les expériences, runs,
  paramètres, métriques, tags, modèles enregistrés, versions et alias ;
- `artifacts/` contient les fichiers produits par les runs : modèles sérialisés,
  graphiques, rapports, fichiers de configuration et autres artefacts ;
- le dossier `.mlflow` est caché dans Finder parce que son nom commence par un
  point ;
- ce dossier ne dépend d'aucun projet Git. La suppression ou le déplacement
  d'un dépôt ne supprime donc pas automatiquement la plateforme MLflow.

La configuration par défaut est :

```text
MLFLOW_HOME=/Users/surelmanda/.mlflow
MLFLOW_TRACKING_URI=sqlite:////Users/surelmanda/.mlflow/mlflow.db
MLFLOW_ARTIFACT_URI=file:///Users/surelmanda/.mlflow/artifacts
```

Attention au nombre de `/` dans l'URI SQLite : `sqlite:////Users/...` représente
un chemin absolu macOS `/Users/...`.

## 3. Vérifier le stockage partagé

Dans un terminal :

```bash
ls -la /Users/surelmanda/.mlflow
```

Pour afficher la taille du stockage :

```bash
du -sh /Users/surelmanda/.mlflow
```

Pour afficher le dossier dans Finder :

```bash
open /Users/surelmanda/.mlflow
```

Dans Finder, le raccourci `Cmd + Shift + .` permet d'afficher ou masquer les
fichiers cachés.

## 4. Démarrer l'interface MLflow

Depuis la racine du projet `health_lifestyle_diabetes` :

```bash
poetry run python scripts/start_mlflow_server.py
```

Le script utilise automatiquement :

```text
Backend : sqlite:////Users/surelmanda/.mlflow/mlflow.db
Artefacts : file:///Users/surelmanda/.mlflow/artifacts
Adresse : http://127.0.0.1:5000
```

Toujours démarrer le serveur avec un seul worker (`--workers 1`) tant que le
backend est SQLite. `mlflow server` utilise 4 workers par défaut ; avec un
backend SQLite, chaque worker ouvre ses propres connexions et fuit des
descripteurs de fichiers, jusqu'à atteindre la limite système (`ulimit -n`,
souvent 256 sur macOS). Le symptôme est une erreur `disk I/O error` renvoyée
par l'API dès qu'on cherche à lister les expériences ou les runs — voir
« Le serveur répond mais aucune expérience ni run n'apparaît » en section 12.
SQLite sérialise déjà les écritures : plusieurs workers
n'apportent aucun gain de débit et ne sont utiles qu'avec un backend
PostgreSQL/MySQL (section 13).

Une fois le message de démarrage affiché, ouvrir :

```text
http://127.0.0.1:5000
```

Le terminal qui exécute le serveur doit rester ouvert. `Ctrl + C` arrête le
serveur, mais ne supprime aucune expérience ni aucun modèle.

Le notebook de démonstration peut également démarrer l'interface :

```text
notebook/06_mlflow_functionality_walkthrough.ipynb
```

Dans ce cas, le kernel Jupyter doit rester actif.

## 5. Connecter un nouveau projet à la plateforme

### 5.1 Installer MLflow

Avec Poetry :

```bash
poetry add mlflow
```

Vérifier l'installation :

```bash
poetry run python -c "import mlflow; print(mlflow.__version__)"
```

### 5.2 Définir la connexion

Solution explicite pour n'importe quel projet :

```python
from pathlib import Path
import mlflow

mlflow_home = Path.home() / ".mlflow"
mlflow.set_tracking_uri(f"sqlite:///{mlflow_home / 'mlflow.db'}")
```

Puis définir un nom d'expérience propre au projet :

```python
mlflow.set_experiment("nom_du_projet")
```

Exemple d'une run minimale :

```python
import mlflow

mlflow.set_experiment("credit_risk")

with mlflow.start_run(run_name="xgboost_baseline"):
    mlflow.log_param("max_depth", 6)
    mlflow.log_metric("test_auc_roc", 0.87)
```

Après cette exécution, l'expérience `credit_risk` apparaît dans la même
interface que `health_lifestyle_diabetes`.

### 5.3 Utiliser des variables d'environnement

Dans un terminal :

```bash
export MLFLOW_HOME="$HOME/.mlflow"
export MLFLOW_TRACKING_URI="sqlite:///$HOME/.mlflow/mlflow.db"
export MLFLOW_ARTIFACT_URI="file://$HOME/.mlflow/artifacts"
```

Ces variables peuvent être ajoutées à `~/.zshrc` pour être disponibles dans
tous les nouveaux terminaux :

```bash
export MLFLOW_HOME="$HOME/.mlflow"
export MLFLOW_TRACKING_URI="sqlite:///$HOME/.mlflow/mlflow.db"
export MLFLOW_ARTIFACT_URI="file://$HOME/.mlflow/artifacts"
```

Après modification de `~/.zshrc` :

```bash
source ~/.zshrc
```

Les variables d'environnement ont priorité sur les valeurs par défaut du code.

## 6. Organisation recommandée des expériences

Utiliser une expérience par projet et plusieurs runs par expérience :

```text
MLflow partagé
├── health_lifestyle_diabetes
│   ├── catboost_20260712_101500
│   ├── xgboost_20260712_102000
│   └── lightgbm_20260712_102500
├── credit_risk
│   ├── xgboost_baseline
│   └── catboost_tuned
└── rice_health_ai
    ├── resnet_baseline
    └── efficientnet_calibrated
```

Ne pas créer une expérience différente pour chaque algorithme. Une expérience
représente le projet ou le problème métier ; les algorithmes sont comparés sous
forme de runs dans cette expérience.

Convention recommandée :

```text
Nom d'expérience : nom_du_projet
Nom de run : modele_YYYYMMDD_HHMMSS
Tag project : nom_du_projet
Tag environment : dev | staging | production
Tag purpose : baseline | tuning | calibration | integration_test
```

## 7. Ce qu'il faut enregistrer dans chaque run

### Paramètres

- nom et version de l'algorithme ;
- hyperparamètres ;
- random seed ;
- seuil de décision ;
- version du pipeline de features ;
- taille des partitions train, validation et test.

### Métriques

- AUC ROC et AUC PR ;
- accuracy ;
- precision ;
- recall ;
- F1-score ;
- taux de faux positifs et de faux négatifs ;
- métriques de calibration si des probabilités sont utilisées.

Les métriques finales doivent provenir du jeu de test non utilisé pendant
l'entraînement et le réglage des hyperparamètres.

### Artefacts

- modèle sérialisé ;
- matrice de confusion ;
- courbes d'apprentissage ;
- courbe de calibration ;
- liste des features ;
- configuration YAML ;
- rapport d'évaluation.

### Tags

- projet ;
- environnement ;
- objectif de la run ;
- famille de modèle ;
- version des données ou identifiant du dataset.

## 8. Model Registry

Le Model Registry conserve les versions des modèles retenus.

Convention recommandée :

```text
Nom enregistré : nom_du_projet_nom_du_modele
Alias candidate : modèle en cours de validation
Alias champion : modèle actuellement retenu
Alias archived : ancien modèle conservé pour audit
```

Exemple :

```python
from mlflow import MlflowClient

client = MlflowClient()
client.set_registered_model_alias(
    name="health_lifestyle_diabetes_catboost",
    alias="candidate",
    version="1",
)
```

Un alias est préférable à un numéro codé en dur dans le code d'inférence :

```python
model_uri = "models:/health_lifestyle_diabetes_catboost@candidate"
```

## 9. Sauvegarder la plateforme MLflow

Le serveur doit être arrêté avant une sauvegarde cohérente de SQLite.

Sauvegarde simple :

```bash
cp -R /Users/surelmanda/.mlflow /chemin/vers/sauvegarde/mlflow-backup
```

Sauvegarde datée :

```bash
cp -R "$HOME/.mlflow" "$HOME/mlflow-backup-$(date +%Y%m%d-%H%M%S)"
```

Il faut sauvegarder ensemble `mlflow.db` et `artifacts/`. Sauvegarder uniquement
la base conserve les métadonnées, mais pas nécessairement les fichiers des
modèles.

## 10. Restaurer une sauvegarde

1. arrêter le serveur MLflow ;
2. sauvegarder ou renommer l'état actuel ;
3. remettre ensemble la base et les artefacts ;
4. redémarrer le serveur ;
5. vérifier les expériences et charger un modèle.

Exemple conceptuel :

```bash
mv "$HOME/.mlflow" "$HOME/.mlflow-before-restore"
cp -R /chemin/vers/sauvegarde/mlflow-backup "$HOME/.mlflow"
```

Ne pas exécuter une restauration pendant qu'une run ou le serveur écrit dans la
base.

## 11. Anciennes bases propres à un projet

Une ancienne base située dans un dépôt, par exemple :

```text
health_lifestyle_diabetes/mlflow.db
```

est une archive séparée. Elle n'est pas automatiquement fusionnée dans la base
partagée. Ne pas la supprimer avant d'avoir vérifié si elle contient des runs ou
modèles encore nécessaires.

La copie brute d'une base SQLite dans une autre base n'est pas une migration.
Une migration doit préserver les identifiants, métadonnées et URI des artefacts.

Pour les nouvelles exécutions, utiliser uniquement `~/.mlflow`. Les expériences
importantes d'une ancienne base peuvent être rejouées ou migrées avec une
procédure contrôlée.

## 12. Dépannage

### `http://127.0.0.1:5000` ne s'ouvre pas

Vérifier que le serveur est encore actif dans le terminal :

```bash
poetry run python scripts/start_mlflow_server.py
```

Tester l'endpoint de santé :

```bash
curl http://127.0.0.1:5000/health
```

Résultat attendu :

```text
OK
```

### Le port 5000 est déjà utilisé

Identifier le processus :

```bash
lsof -nP -iTCP:5000 -sTCP:LISTEN
```

Ou utiliser temporairement un autre port :

```bash
MLFLOW_PORT=5001 poetry run python scripts/start_mlflow_server.py
```

Puis ouvrir `http://127.0.0.1:5001`.

### Un projet n'apparaît pas

Dans ce projet, afficher l'URI réellement utilisée :

```python
import mlflow
print(mlflow.get_tracking_uri())
```

Valeur attendue :

```text
sqlite:////Users/surelmanda/.mlflow/mlflow.db
```

Si l'URI pointe vers `./mlruns`, `./mlflow.db` ou une autre base, le projet écrit
encore dans un silo local.

### Une expérience apparaît mais pas le modèle

Vérifier séparément :

- la page de la run pour les paramètres et métriques ;
- la section des logged models dans MLflow 3 ;
- le Model Registry pour les modèles enregistrés et leurs versions ;
- l'existence de `~/.mlflow/artifacts/`.

### Le serveur répond mais aucune expérience ni run n'apparaît

Le health check peut renvoyer `200 OK` alors que la base est inaccessible.
Tester directement l'API :

```bash
curl "http://127.0.0.1:5000/api/2.0/mlflow/experiments/search?max_results=50"
```

Si la réponse contient :

```text
sqlite3.OperationalError: disk I/O error
```

la base SQLite elle-même n'est pas forcément corrompue. Vérifier d'abord son
intégrité :

```bash
sqlite3 ~/.mlflow/mlflow.db "PRAGMA integrity_check;"
```

Si le résultat est `ok`, la cause la plus probable est un épuisement des
descripteurs de fichiers d'un des workers du serveur. Identifier le processus
et ses workers :

```bash
ps aux | grep -i mlflow | grep -v grep
lsof -p <PID_DU_WORKER> | wc -l
launchctl limit maxfiles
```

Si le nombre de descripteurs ouverts par worker approche la limite (souvent
256 sur macOS), c'est confirmé. Ce cas apparaît quand le serveur a démarré
avec plusieurs workers (`mlflow server` en utilise 4 par défaut) sur un
backend SQLite — voir section 4. La correction est de tuer tout l'arbre de
processus du serveur et de le relancer avec un seul worker :

```bash
kill <PID_DU_PROCESS_PARENT>
poetry run python -m mlflow server \
  --backend-store-uri "sqlite:///$HOME/.mlflow/mlflow.db" \
  --default-artifact-root "file://$HOME/.mlflow/artifacts" \
  --host 127.0.0.1 --port 5000 --workers 1
```

Redémarrer avec les mêmes 4 workers par défaut ne corrige rien : la fuite de
descripteurs reprend au même rythme.

### La commande `poetry run mlflow` est introuvable

Utiliser le module Python de l'environnement Poetry :

```bash
poetry run python -m mlflow --version
```

Le script `scripts/start_mlflow_server.py` utilise déjà cette méthode.

## 13. Passer plus tard à un serveur distant

SQLite convient à un usage local individuel. Pour une équipe, plusieurs
machines ou un environnement de production, utiliser un serveur MLflow central
avec une base PostgreSQL et un stockage d'objets compatible S3.

Dans ce cas, les projets ne changent pas leur logique de tracking. Ils changent
seulement la configuration :

```bash
export MLFLOW_TRACKING_URI="https://mlflow.exemple.com"
```

La séparation actuelle entre le code applicatif et l'adaptateur MLflow prépare
déjà cette évolution.

## 14. Checklist pour chaque nouveau projet

- [ ] installer MLflow dans l'environnement du projet ;
- [ ] utiliser `~/.mlflow/mlflow.db` ou définir `MLFLOW_TRACKING_URI` ;
- [ ] utiliser `~/.mlflow/artifacts` ou définir `MLFLOW_ARTIFACT_URI` ;
- [ ] choisir un nom d'expérience unique pour le projet ;
- [ ] créer une run distincte par entraînement ;
- [ ] enregistrer paramètres, métriques, tags, artefacts et modèle ;
- [ ] fermer la run même en cas d'erreur ;
- [ ] vérifier la run dans l'interface partagée ;
- [ ] utiliser les alias `candidate` et `champion` dans le Model Registry ;
- [ ] sauvegarder périodiquement la base et les artefacts ensemble.

## 15. Références dans ce dépôt

- configuration :
  `src/churn_gym/infrastructure/tracking/mlflow_setup.py` ;
- adaptateur MLflow :
  `src/churn_gym/infrastructure/tracking/mlflow_tracker.py` ;
- port du domaine :
  `src/churn_gym/domain/interfaces/experiment_tracker.py` ;
- lancement du serveur : `scripts/start_mlflow_server.py` ;
- notebook de vérification (sanity check) : `notebooks/00_sanity_check.ipynb`.

Cette note doit être consultée avant toute nouvelle intégration MLflow ou toute
modification de l'emplacement de la base et des artefacts.

Elle est partagée telle quelle entre tous les projets locaux (copie identique
dans `health_lifestyle_diabetes/docs/mlflow-plateforme-partagee.md`) ; seule
cette section 15 diffère d'un dépôt à l'autre.
