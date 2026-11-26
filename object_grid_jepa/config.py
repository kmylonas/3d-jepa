"""Scientific defaults. Hardware adaptation changes microbatch, not these values."""
from dataclasses import asdict, dataclass
import hashlib
import json


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class GridConfig:
    size: int = 16
    lower: float = -.08
    upper: float = .08

    def __post_init__(self):
        if self.size<2 or self.upper<=self.lower:
            raise ValueError('Invalid grid extent/resolution')

    @property
    def cells(self): return self.size**3

    @property
    def width(self): return (self.upper-self.lower)/self.size


@dataclass(frozen=True)
class DataConfig:
    per_family: int = 100
    full_points: int = 8192
    partial_points: int = 4096
    image_size: int = 128
    seed: int = 42

    def __post_init__(self):
        if self.per_family<3 or min(self.full_points,self.partial_points,self.image_size)<1:
            raise ValueError('Need >=3 shapes per family and positive sample/image sizes')


@dataclass(frozen=True)
class ModelConfig:
    grid: GridConfig = GridConfig()
    width: int = 96
    depth: int = 4
    predictor_width: int = 48
    predictor_depth: int = 2
    heads: int = 4

    def __post_init__(self):
        if any(w%6 or w%self.heads for w in [self.width,self.predictor_width]):
            raise ValueError('Widths must divide into 3 sin/cos axes and attention heads')


def model_config(value):
    value=dict(value)
    value['grid']=GridConfig(**value['grid'])
    return ModelConfig(**value)


def config_dict(value): return asdict(value)
