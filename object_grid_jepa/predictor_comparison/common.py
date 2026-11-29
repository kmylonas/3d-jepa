"""Frozen pathway identity and original JEPA predictor inference."""
from pathlib import Path

import numpy as np
import torch

from ..config import digest
from ..encoder_comparison.common import load_encoders,state_hash,source_hash as encoder_source_hash
from ..student_readout.common import student_features
from ..decoding.evaluate import partial_features
from ..decoding.io import file_sha256,extraction_signature,load_frozen_jepa

ARMS=('jepa','random','predictor')
TOKEN_POLICIES=dict(jepa='all_grid_cells',random='all_grid_cells',predictor='observed_cells')
NORMALIZATION=dict(jepa='layer_norm',random='layer_norm',predictor='raw_predictor_output')


def source_hash():
    return digest(dict(primitives=encoder_source_hash(),comparison={p.name:file_sha256(p)
                  for p in sorted(Path(__file__).parent.glob('*.py'))}))


def pathway_hash(arm,model):
    if arm not in ARMS:raise ValueError('Unknown pathway arm')
    # The EMA teacher is saved in GridJEPA but is never part of inference.
    return state_hash({k:v for k,v in model.state_dict().items() if arm!='predictor' or not k.startswith('teacher.')})


def load_pathways(checkpoint,data_hash,device,verification=False):
    models,metadata=load_encoders(checkpoint,data_hash,device,verification)
    predictor,_=load_frozen_jepa(checkpoint,data_hash,device,verification)
    if state_hash(predictor.student.state_dict())!=metadata['encoder_hashes']['jepa']:
        raise ValueError('Predictor pathway student differs from trained encoder')
    models['predictor']=predictor
    metadata.pop('encoder_hashes')
    metadata.update(feature_source='matched_frozen_pathways',
                    pathway_hashes={a:pathway_hash(a,m) for a,m in models.items()},
                    encoder_pretrained=dict(jepa=True,random=False,predictor=True),
                    predictor_used={a:a=='predictor' for a in ARMS},
                    token_policies=TOKEN_POLICIES,feature_normalization=NORMALIZATION)
    return models,metadata


@torch.no_grad()
def features_for(arm,model,cloud):
    """Only supplied XYZ enters either full or partial pathway; no teacher/mesh."""
    if arm not in ARMS:raise ValueError('Unknown pathway arm')
    values=partial_features(model,cloud) if arm=='predictor' else student_features(model,cloud)
    if values.shape!=(model.config.grid.cells,model.config.width) or not np.isfinite(values).all():
        raise ValueError('Invalid ordered dense pathway features')
    return values
