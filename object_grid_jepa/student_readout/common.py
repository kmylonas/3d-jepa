"""Experiment identity, final-checkpoint restoration and student-only inference."""
from pathlib import Path
import json
import zipfile

import numpy as np
import torch
from torch.nn import functional as F

from ..config import digest
from ..data import atomic_json
from ..runtime import autocast_context
from ..decoding.io import (file_sha256, load_frozen_jepa, decoder_source_hash,
                          extraction_signature, safe_extract, restore_inputs as restore_pilot)


def source_hash():
    return digest(dict(primitives=decoder_source_hash(),student={p.name:file_sha256(p)
                  for p in sorted(Path(__file__).parent.glob('*.py'))}))


def restore_inputs(dataset_zip,results_zip,work,verification=False):
    # Reuse the validated archived dataset restoration; select final weights explicitly.
    with zipfile.ZipFile(results_zip) as bundle:
        if 'runs/mixed/last.pt' not in bundle.namelist():raise ValueError('Final mixed/last.pt missing from results ZIP')
    restored=restore_pilot(dataset_zip,results_zip,work,verification)
    root=safe_extract(results_zip,Path(work)/'jepa_source',selected={'runs/mixed/last.pt'})
    checkpoint=root/'runs/mixed/last.pt'
    path=Path(work)/'input_archives.json';record=json.loads(path.read_text())
    record.update(jepa_checkpoint_sha256=file_sha256(checkpoint),checkpoint_member='runs/mixed/last.pt')
    atomic_json(path,record)
    print('[student] Selected final mixed/last.pt; student weights only for feature extraction.',flush=True)
    return dict(data=restored['data'],checkpoint=checkpoint)


def load_student(checkpoint,data_hash,device,verification=False):
    state=torch.load(checkpoint,map_location='cpu',weights_only=False)
    tiny_fixture=verification and state['run'].get('verification_only') is True
    budget=state['run'].get('steps')
    if not tiny_fixture and (not isinstance(budget,int) or isinstance(budget,bool) or budget<1 or state['step']!=budget):
        raise ValueError('Final student requires a completed mixed run: checkpoint step must equal its declared update budget')
    del state
    model,metadata=load_frozen_jepa(checkpoint,data_hash,device,verification)
    encoder=model.student.requires_grad_(False).eval()
    metadata.update(feature_source='frozen_student',predictor_used=False,
                    token_policy='all_grid_cells_zero_content_plus_position_for_no_samples',
                    normalization='per_cell_layer_norm')
    return encoder,metadata


@torch.no_grad()
def student_features(encoder,points):
    """Only observed XYZ enters this function. Include fixed positions for all cells."""
    device=next(encoder.parameters()).device
    cloud=torch.as_tensor(points,dtype=torch.float32,device=device)
    if cloud.ndim!=2 or cloud.shape[1]!=3 or not len(cloud):raise ValueError('Need a nonempty XYZ cloud')
    with autocast_context(device):
        features,indices=encoder([cloud])  # keep=None deliberately includes every grid cell.
    expected=torch.arange(encoder.config.grid.cells,device=device)
    if not torch.equal(indices[0],expected):raise ValueError('Student diagnostic requires every fixed grid position')
    return F.layer_norm(features[0].float(),(encoder.config.width,)).cpu().numpy()



def persist_source_revision(value,destination):
    """Resolved repository+commit identify source; requested_ref may be an alias."""
    destination=Path(destination)
    if not value.get('repository') or not value.get('commit'):raise ValueError('Missing source repository/commit identity')
    if destination.exists():
        previous=json.loads(destination.read_text())
        if any(previous.get(k)!=value[k] for k in ['repository','commit']):
            raise ValueError('Existing source revision differs; use the recorded commit or a new output folder')
        return  # Retain the original requested ref and recorded bytes.
    atomic_json(destination,value)


def main():
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['dataset-zip','results-zip','work']:p.add_argument('--'+name,type=Path,required=True)
    args=p.parse_args();restore_inputs(args.dataset_zip,args.results_zip,args.work)


if __name__=='__main__':main()
