from churn_gym.application.use_cases.build_features import BuildFeaturesUseCase


class FakeFeaturePipeline:
    def __init__(self, output):
        self.output = output
        self.run_calls = []

    def run(self, records):
        self.run_calls.append(list(records))
        return self.output


def test_execute_delegates_to_pipeline_run():
    pipeline = FakeFeaturePipeline(output=["feature_vector"])
    use_case = BuildFeaturesUseCase(pipeline)

    result = use_case.execute(["member_record_1"])

    assert result == ["feature_vector"]
    assert pipeline.run_calls == [["member_record_1"]]
