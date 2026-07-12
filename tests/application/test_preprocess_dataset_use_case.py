from churn_gym.application.use_cases.preprocess_dataset import PreprocessDatasetUseCase


class FakePipeline:
    def __init__(self):
        self.fit_calls = []
        self.transform_calls = []
        self.fit_transform_calls = []

    def fit(self, raw_records):
        self.fit_calls.append(list(raw_records))
        return self

    def transform(self, raw_records):
        self.transform_calls.append(list(raw_records))
        return ["transformed"] * len(self.transform_calls[-1])

    def fit_transform(self, raw_records):
        self.fit_transform_calls.append(list(raw_records))
        return ["fit_transformed"] * len(self.fit_transform_calls[-1])


def test_fit_delegates_to_pipeline_and_returns_self_for_chaining():
    pipeline = FakePipeline()
    use_case = PreprocessDatasetUseCase(pipeline)

    result = use_case.fit(["r1", "r2"])

    assert result is use_case
    assert pipeline.fit_calls == [["r1", "r2"]]


def test_transform_delegates_to_pipeline():
    pipeline = FakePipeline()
    use_case = PreprocessDatasetUseCase(pipeline)

    result = use_case.transform(["r1"])

    assert result == ["transformed"]
    assert pipeline.transform_calls == [["r1"]]


def test_execute_uses_fit_transform_not_separate_fit_and_transform():
    pipeline = FakePipeline()
    use_case = PreprocessDatasetUseCase(pipeline)

    result = use_case.execute(["r1", "r2", "r3"])

    assert result == ["fit_transformed"] * 3
    assert pipeline.fit_calls == []
    assert pipeline.transform_calls == []
