"""Fixture tome: a miniature of max/pipelines/lib/registry.py.

This file exists so `nav-fixture` and the eval can grep/read a REAL on-disk
tree deterministically, with no Modular install present. It mirrors the shape
of the API the live scenario mines, not its implementation.
"""


class PipelineTask:
    TEXT_GENERATION = "text_generation"
    EMBEDDINGS_GENERATION = "embeddings_generation"


class PipelineRegistry:
    """Maps registered model architectures to pipeline factories."""

    def retrieve(self, pipeline_config, task=PipelineTask.TEXT_GENERATION,
                 override_architecture=None):
        """Load the tokenizer and pipeline for the config's model.

        Returns:
            (tokenizer, pipeline): the tokenizer delegate and a pipeline whose
            generate_async/execute drives the model in-process.
        """
        raise NotImplementedError


PIPELINE_REGISTRY = PipelineRegistry()
