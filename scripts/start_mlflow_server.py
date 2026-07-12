"""Start the shared local MLflow server used by all projects.

The backend (SQLite database + artifacts) lives outside this repository, in
the user's home folder, so every local project (churn_gym, health_lifestyle_diabetes,
etc.) reads and writes to the same MLflow instance. See
docs/mlflow-plateforme-partagee.md for the full rationale.

Always runs with a single worker: with a SQLite backend, each extra worker
opens its own set of connections and leaks file descriptors until the
system limit (`ulimit -n`) is hit, surfacing as `disk I/O error` once enough
runs/experiments accumulate. Multiple workers only help with a
PostgreSQL/MySQL backend.
"""

import os
import subprocess
import sys
from pathlib import Path


def main() -> int:
    mlflow_home = Path(
        os.getenv("MLFLOW_HOME", Path.home() / ".mlflow")
    ).expanduser().resolve()
    mlflow_home.mkdir(parents=True, exist_ok=True)
    artifacts = mlflow_home / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)

    command = [
        sys.executable,
        "-m",
        "mlflow",
        "server",
        "--backend-store-uri",
        f"sqlite:///{mlflow_home / 'mlflow.db'}",
        "--default-artifact-root",
        artifacts.as_uri(),
        "--host",
        os.getenv("MLFLOW_HOST", "127.0.0.1"),
        "--port",
        os.getenv("MLFLOW_PORT", "5000"),
        "--workers",
        "1",
    ]
    print(f"Shared MLflow home: {mlflow_home}")
    print(f"UI: http://{os.getenv('MLFLOW_HOST', '127.0.0.1')}:{os.getenv('MLFLOW_PORT', '5000')}")
    return subprocess.call(command)


if __name__ == "__main__":
    raise SystemExit(main())
