"""Frozen trained/random encoder identity and shared experiment provenance."""
from dataclasses import asdict
import hashlib
from pathlib import Path

import torch

from ..config import digest
from ..model import Encoder
from ..student_readout.common import load_student,student_features,source_hash as student_source_hash
from ..decoding.io import file_sha256,extraction_signature

ARMS=('jepa','random')


def source_hash():
    return digest(dict(primitives=student_source_hash(),comparison={p.name:file_sha256(p)
                  for p in sorted(Path(__file__).parent.glob('*.py'))}))


def state_hash(state):
    value=hashlib.sha256()
    for name,tensor in sorted(state.items()):
        array=tensor.detach().cpu().contiguous().numpy()
        value.update(name.encode());value.update(str(array.dtype).encode());value.update(str(array.shape).encode());value.update(array.tobytes())
    return value.hexdigest()


def load_encoders(checkpoint,data_hash,device,verification=False):
    trained,metadata=load_student(checkpoint,data_hash,device,verification)
    state=torch.load(checkpoint,map_location='cpu',weights_only=False)
    seed=state['run'].get('seed',0 if verification else None)
    if not isinstance(seed,int) or isinstance(seed,bool) or not 0<=seed<2**32:raise ValueError('Need the original JEPA initialization seed')
    # GridJEPA constructs its student first on CPU; this reproduces that initialization.
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(torch.Generator(device='cpu').manual_seed(seed).get_state())
        random=Encoder(trained.config)
    random.requires_grad_(False).eval().to(device)
    encoders=dict(jepa=trained,random=random)
    metadata.update(feature_source='matched_frozen_encoders',encoder_seed=seed,model_config=asdict(trained.config),
                    encoder_hashes={arm:state_hash(model.state_dict()) for arm,model in encoders.items()},
                    encoder_pretrained=dict(jepa=True,random=False),predictor_used=False)
    return encoders,metadata
