import time

import pytest
import yaml
from churn_gym.presentation.api.model import retrieval


def test_latest_by_mtime_prefers_newest_file_not_alphabetically_last(tmp_path):
    """
    Regression test for the real bug this helper fixed: a legacy file whose
    name sorts alphabetically AFTER timestamped files (e.g. "catboost_model.cbm"
    sorts after "catb_20260101_model.cbm" because 'o' > '_') must still lose to
    the actually-newest file once mtime is used instead of filename order.
    """
    old_but_alphabetically_last = tmp_path / "catboost_model.cbm"
    old_but_alphabetically_last.write_text("old")
    time.sleep(0.01)
    newest = tmp_path / "catb_20260101_model.cbm"
    newest.write_text("new")

    result = retrieval._latest_by_mtime([old_but_alphabetically_last, newest])
    assert result == newest


def test_get_trained_model_raises_when_no_candidates(tmp_path, monkeypatch):
    models_dir = tmp_path / "artifacts" / "models"
    models_dir.mkdir(parents=True)
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "paths.yaml").write_text(yaml.dump({"paths": {"models_dir": "artifacts/models"}}))

    monkeypatch.setattr(retrieval, "get_repository_root", lambda: tmp_path)

    with pytest.raises(FileNotFoundError):
        retrieval.get_trained_model()


def test_get_fitted_preprocessing_pipeline_raises_when_no_candidates(tmp_path, monkeypatch):
    models_dir = tmp_path / "artifacts" / "models"
    models_dir.mkdir(parents=True)
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "paths.yaml").write_text(yaml.dump({"paths": {"models_dir": "artifacts/models"}}))

    monkeypatch.setattr(retrieval, "get_repository_root", lambda: tmp_path)

    with pytest.raises(FileNotFoundError):
        retrieval.get_fitted_preprocessing_pipeline()
