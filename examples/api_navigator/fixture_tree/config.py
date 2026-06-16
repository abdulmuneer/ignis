"""Fixture tome: a miniature PipelineConfig (second file so grep has a tree)."""


class PipelineConfig:
    """Nested pipeline configuration: models / runtime / sampling."""

    def __init__(self, models=None, runtime=None, sampling=None):
        self.models = models
        self.runtime = runtime
        self.sampling = sampling
