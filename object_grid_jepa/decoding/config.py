from dataclasses import dataclass


@dataclass(frozen=True)
class DecoderConfig:
    hidden: int = 128
    depth: int = 3
    steps: int = 3000
    objects_per_step: int = 4
    queries_per_object: int = 1024
    cache_queries: int = 16384
    validate_every: int = 100
    learning_rate: float = .001
    seed: int = 17
    mesh_resolution: int = 64
    test_views: int = 4
    surface_samples: int = 2048
    query_chunk: int = 8192

    def __post_init__(self):
        integers = [self.hidden, self.depth, self.steps, self.objects_per_step,
                    self.queries_per_object, self.cache_queries, self.validate_every,
                    self.mesh_resolution, self.test_views, self.surface_samples, self.query_chunk]
        if min(integers) < 1 or self.mesh_resolution < 4 or self.learning_rate <= 0:
            raise ValueError('Decoder sizes, steps and learning rate must be positive')
        if self.test_views not in [1, 4, 24]:
            raise ValueError('Use 1 verification view, 4 pilot views, or all24 views')
