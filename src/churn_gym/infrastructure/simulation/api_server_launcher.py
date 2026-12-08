from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path
from typing import Optional
from urllib.request import urlopen

from churn_gym.infrastructure.logging.loguru_logger import LoguruLogger


class ApiServerLauncher:
    """
    Starts a FastAPI app (given as a `module.path:attribute` uvicorn target)
    as a background subprocess and waits for `/health` to respond — the same
    "start it if it's not already running, then poll /health" pattern
    `notebooks/00_sanity_check.ipynb` uses for the project MLflow UI.
    """

    def __init__(
        self,
        app_import_path: str,
        host: str = "127.0.0.1",
        port: int = 8001,
        startup_timeout_seconds: float = 20.0,
    ):
        self.app_import_path = app_import_path
        self.host = host
        self.port = port
        self.startup_timeout_seconds = startup_timeout_seconds
        self.base_url = f"http://{host}:{port}"
        self.logger = LoguruLogger()
        self.process: Optional[subprocess.Popen] = None

    def is_healthy(self) -> bool:
        try:
            with urlopen(f"{self.base_url}/health", timeout=2) as response:
                return response.status == 200
        except Exception:
            return False

    def start(self, cwd: Optional[Path] = None) -> str:
        if self.is_healthy():
            self.logger.info(f"API already running at {self.base_url}")
            return self.base_url

        self.process = subprocess.Popen(
            [
                sys.executable, "-m", "uvicorn", self.app_import_path,
                "--host", self.host, "--port", str(self.port),
            ],
            cwd=cwd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        deadline = time.time() + self.startup_timeout_seconds
        while time.time() < deadline:
            if self.is_healthy():
                self.logger.info(f"API ready at {self.base_url}")
                return self.base_url
            if self.process.poll() is not None:
                raise RuntimeError(
                    f"API process for {self.app_import_path} exited early "
                    f"with code {self.process.returncode}"
                )
            time.sleep(0.5)

        self.stop()
        raise TimeoutError(
            f"{self.app_import_path} did not become healthy within "
            f"{self.startup_timeout_seconds}s"
        )

    def stop(self) -> None:
        if self.process and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
            self.logger.info(f"API process stopped ({self.app_import_path})")
