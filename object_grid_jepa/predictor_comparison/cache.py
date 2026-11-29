"""Paired frozen features with exactly shared geometry supervision."""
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
from .common import ARMS,load_pathways,features_for,source_hash,file_sha256,extraction_signature,state_hash

FILES=tuple(f'{a}.npy' for a in ARMS)+('queries.npy','occupancy.npy')


def supervision_hash(records):
    return digest({key:{n:files[n] for n in ['queries.npy','occupancy.npy']} for key,files in records.items()})


def prepare_cache(data,checkpoint,output,config=DecoderConfig(),verification=False):
    if not torch.cuda.is_available() and not verification:raise RuntimeError('Extract comparison features in the Colab GPU runtime')
    data,output=Path(data),Path(output);manifest=load_manifest(data)
    if verification and (len(manifest['objects'])>12 or config.cache_queries>512 or manifest['config']['full_points']>512):
        raise ValueError('CPU verification requires at most12 tiny objects,512 points/queries')
    device=torch.device('cpu' if verification else 'cuda');encoders,meta=load_pathways(checkpoint,manifest['hash'],device,verification)
    meta.update(version=1,data_hash=manifest['hash'],objects=manifest['objects'],training_input='full_cloud',shared_supervision=True,
                cache_queries=config.cache_queries,query_seed=config.seed,source_hash=source_hash(),
                extraction=extraction_signature(device),verification_only=verification)
    meta['hash']=digest(meta);output.mkdir(parents=True,exist_ok=True);path=output/'manifest.json'
    if path.exists() and json.loads(path.read_text())!=meta:raise ValueError('Comparison cache source/config/runtime differs; choose a new directory')
    atomic_json(path,meta);atomic_json(output/'hardware.json',hardware_report());started=time.monotonic()
    weights=output/'random_encoder.pt'
    if not weights.exists() or state_hash(torch.load(weights,map_location='cpu',weights_only=False)['model'])!=meta['pathway_hashes']['random']:
        temporary=weights.with_suffix('.tmp')
        torch.save(dict(model={k:v.cpu() for k,v in encoders['random'].state_dict().items()},seed=meta['encoder_seed'],
                        model_config=meta['model_config'],pretrained=False),temporary);temporary.replace(weights)
    grid=encoders['jepa'].config.grid
    for i,obj in enumerate(manifest['objects'],1):
        folder=output/obj['id'];marker=folder/'record.json'
        if marker.exists():
            record=json.loads(marker.read_text())
            if (record.get('cache_hash')==meta['hash'] and set(record.get('files',{}))==set(FILES) and
                all((folder/n).is_file() and file_sha256(folder/n)==record['files'][n] for n in FILES)):
                print(f'[comparison cache] {i}/{len(manifest["objects"])} {obj["id"]}: reused',flush=True);continue
        with np.load(data/obj['id']/'full.npz',allow_pickle=False) as z:
            full=z['full'];mesh=trimesh.Trimesh(vertices=z['vertices'],faces=z['faces'],process=False)
        for arm in ARMS:atomic_array(folder/f'{arm}.npy',features_for(arm,encoders[arm],full))
        rng=np.random.default_rng(int(digest([obj['id'],config.seed,'decoder_queries'])[:8],16))
        uniform=rng.uniform(grid.lower,grid.upper,(config.cache_queries//2,3))
        near=sample_surface(mesh,config.cache_queries-len(uniform),obj['sample_seed']+config.seed)
        near+=rng.normal(0,grid.width*.5,near.shape)
        queries=np.clip(np.concatenate([uniform,near]),grid.lower,grid.upper).astype(np.float32)
        atomic_array(folder/'queries.npy',queries);atomic_array(folder/'occupancy.npy',solid_occupancy(obj,queries).astype(np.float32))
        atomic_json(marker,dict(cache_hash=meta['hash'],files={n:file_sha256(folder/n) for n in FILES}))
        print(f'[comparison cache] {i}/{len(manifest["objects"])} {obj["id"]}: JEPA + random + predictor frozen features, shared targets',flush=True)
    records={o['id']:json.loads((output/o['id']/'record.json').read_text())['files'] for o in manifest['objects']}
    atomic_json(output/'ready.json',dict(cache_hash=meta['hash'],records=records,content_hash=digest(records),
                supervision_hash=supervision_hash(records),random_encoder_file_sha256=file_sha256(weights)))
    print(f'[comparison cache] Complete in {(time.monotonic()-started)/60:.2f}min; seed={meta["encoder_seed"]}',flush=True)
    return meta


class Records:
    def __init__(self,root,arm,split):
        if arm not in ARMS:raise ValueError('Unknown encoder arm')
        self.root=Path(root);self.arm=arm;self.manifest=json.loads((self.root/'manifest.json').read_text())
        meta=self.manifest;ready=json.loads((self.root/'ready.json').read_text())
        if (meta['source_hash']!=source_hash() or digest({k:v for k,v in meta.items() if k!='hash'})!=meta['hash'] or
            ready['cache_hash']!=meta['hash'] or digest(ready['records'])!=ready['content_hash'] or
            supervision_hash(ready['records'])!=ready['supervision_hash']):raise ValueError('Comparison cache source/content mismatch')
        if meta['training_input']!='full_cloud' or not meta['shared_supervision']:raise ValueError('Expected shared full-cloud training supervision')
        self.content_hash=ready['content_hash'];self.supervision_hash=ready['supervision_hash'];self.hashes=ready['records']
        if file_sha256(self.root/'random_encoder.pt')!=ready['random_encoder_file_sha256']:raise ValueError('Random encoder checkpoint checksum differs')
        for obj in meta['objects']:
            record=json.loads((self.root/obj['id']/'record.json').read_text())
            if record['cache_hash']!=meta['hash'] or record['files']!=self.hashes.get(obj['id']) or set(record['files'])!=set(FILES):
                raise ValueError('Comparison cache record differs')
        self.objects=[o for o in meta['objects'] if o['split']==split];self.arrays={}
        if not self.objects:raise ValueError('No objects for requested split')

    def get(self,obj):
        if obj['id'] not in self.arrays:
            folder=self.root/obj['id']
            if any(file_sha256(folder/n)!=self.hashes[obj['id']][n] for n in FILES):raise ValueError('Comparison feature/target checksum differs/corrupt')
            self.arrays[obj['id']]=tuple(np.load(folder/n,mmap_mode='r',allow_pickle=False) for n in [f'{self.arm}.npy','queries.npy','occupancy.npy'])
        return self.arrays[obj['id']]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['data','checkpoint','output']:p.add_argument('--'+n,type=Path,required=True)
    args=p.parse_args();torch.set_num_threads(2);prepare_cache(args.data,args.checkpoint,args.output)


if __name__=='__main__':main()
