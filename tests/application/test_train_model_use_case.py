from churn_gym.application.use_cases.train_model import TrainModelUseCase
from churn_gym.domain.entities.model_artifact import ModelArtifact


class FakeTrainer:
    def __init__(self, artifact):
        self.artifact = artifact
        self.train_calls = []

    def train(self, features, eval_features):
        self.train_calls.append((features, eval_features))
        return self.artifact


def test_execute_delegates_to_trainer_with_both_splits():
    artifact = ModelArtifact(
        model_path="model.cbm", numerical_features=["age"], categorical_features=["gender"], feature_names=["age", "gender"]
    )
    trainer = FakeTrainer(artifact)
    use_case = TrainModelUseCase(trainer)

    result = use_case.execute(["train_f1", "train_f2"], ["eval_f1"])

    assert result is artifact
    assert trainer.train_calls == [(["train_f1", "train_f2"], ["eval_f1"])]
