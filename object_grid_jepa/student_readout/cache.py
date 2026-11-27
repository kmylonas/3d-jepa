"""Local full-cloud student features and exact solid occupancy supervision."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
import trimesh

from ..config import digest
from ..data import atomic_json,load_manifest
from ..geometry import sample_surface
from ..runtime import hardware_report
from ..decoding.config import DecoderConfig
from ..decoding.geometry import solid_occupancy
from ..decoding.io import atomic_array
from .common import load_student,student_features,source_hash,extraction_signature,file_sha256

NAMES=('features.npy','queries.npy','occupancy.npy')


def prepare_cache(data,checkpoint,output,config=DecoderConfig(),verification=False):
    if not torch.cuda.is_available() and not verification:raise RuntimeError('Use the Colab GPU runtime for extraction')
    manifest=load_manifest(data)
    if verification and (len(manifest['objects'])>12 or config.cache_queries>512):raise ValueError('CPU verification limited to12 tiny objects and512 queries')
    device=torch.device('cpu' if verification else 'cuda')
    encoder,metadata=load_student(checkpoint,manifest['hash'],device,verification)
    metadata.update(version=1,data_hash=manifest['hash'],training_input='full_cloud',cache_queries=config.cache_queries,
                    query_seed=config.seed,objects=manifest['objects'],extraction=extraction_signature(device),
                    label_source='exact_procedural_64gon_solid',source_hash=source_hash(),verification_only=verification)
    metadata['hash']=digest(metadata)
    output=Path(output);output.mkdir(parents=True,exist_ok=True);path=output/'manifest.json'
    if path.exists() and json.loads(path.read_text())!=metadata:raise ValueError('Student cache source/configuration differs; use a new directory')
    atomic_json(path,metadata);atomic_json(output/'hardware.json',hardware_report());started=time.monotonic()
    for i,obj in enumerate(manifest['objects'],1):
        folder=output/obj['id'];marker=folder/'record.json'
        if marker.exists():
            record=json.loads(marker.read_text())
            if (record.get('cache_hash')==metadata['hash'] and set(record.get('files',{}))==set(NAMES) and
                all((folder/n).is_file() and file_sha256(folder/n)==record['files'][n] for n in NAMES)):
                print(f'[student cache] {i}/{len(manifest["objects"])} {obj["id"]}: reused',flush=True);continue
        with np.load(Path(data)/obj['id']/'full.npz',allow_pickle=False) as z:
            full=z['full'];mesh=trimesh.Trimesh(vertices=z['vertices'],faces=z['faces'],process=False)
        features=student_features(encoder,full)
        rng=np.random.default_rng(int(digest([obj['id'],config.seed,'decoder_queries'])[:8],16))
        uniform=rng.uniform(encoder.config.grid.lower,encoder.config.grid.upper,(config.cache_queries//2,3))
        near=sample_surface(mesh,config.cache_queries-len(uniform),obj['sample_seed']+config.seed)
        near+=rng.normal(0,encoder.config.grid.width*.5,near.shape)
        queries=np.clip(np.concatenate([uniform,near]),encoder.config.grid.lower,encoder.config.grid.upper).astype(np.float32)
        labels=solid_occupancy(obj,queries).astype(np.float32)
        for name,value in zip(NAMES,[features,queries,labels]):atomic_array(folder/name,value)
        atomic_json(marker,dict(cache_hash=metadata['hash'],files={n:file_sha256(folder/n) for n in NAMES}))
        print(f'[student cache] {i}/{len(manifest["objects"])} {obj["id"]}: full-cloud student only',flush=True)
    records={o['id']:json.loads((output/o['id']/'record.json').read_text())['files'] for o in manifest['objects']}
    atomic_json(output/'ready.json',dict(cache_hash=metadata['hash'],records=records,content_hash=digest(records)))
    print(f'[student cache] Complete in {(time.monotonic()-started)/60:.2f}min; cache stays local.',flush=True)
    return metadata


class Records:
    def __init__(self,root,split):
        self.root=Path(root);self.manifest=json.loads((self.root/'manifest.json').read_text())
        if self.manifest['source_hash']!=source_hash():raise ValueError('Student cache feature source differs; rebuild with matching source')
        ready=json.loads((self.root/'ready.json').read_text());self.content_hash=ready['content_hash'];self.hashes=ready['records']
        if (digest({k:v for k,v in self.manifest.items() if k!='hash'})!=self.manifest['hash'] or
            ready['cache_hash']!=self.manifest['hash'] or digest(self.hashes)!=self.content_hash):
            raise ValueError('Student cache manifest/content hash mismatch')
        if self.manifest['feature_source']!='frozen_student' or self.manifest['training_input']!='full_cloud':
            raise ValueError('This decoder requires full-cloud student features')
        for obj in self.manifest['objects']:
            record=json.loads((self.root/obj['id']/'record.json').read_text())
            if record['cache_hash']!=self.manifest['hash'] or record['files']!=self.hashes.get(obj['id']) or set(record['files'])!=set(NAMES):
                raise ValueError('Student cache record identity differs')
        self.objects=[o for o in self.manifest['objects'] if o['split']==split];self.arrays={}
        if not self.objects:raise ValueError('No objects for requested split')

    def get(self,obj):
        if obj['id'] not in self.arrays:
            folder=self.root/obj['id']
            if any(file_sha256(folder/n)!=self.hashes[obj['id']][n] for n in NAMES):raise ValueError('Student cache checksum differs/corrupt')
            self.arrays[obj['id']]=tuple(np.load(folder/n,mmap_mode='r',allow_pickle=False) for n in NAMES)
        return self.arrays[obj['id']]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['data','checkpoint','output']:p.add_argument('--'+name,type=Path,required=True)
    args=p.parse_args();torch.set_num_threads(2);prepare_cache(args.data,args.checkpoint,args.output)


if __name__=='__main__':main()
