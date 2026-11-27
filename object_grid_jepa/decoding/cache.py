"""Frozen teacher features and exact occupancy labels in local runtime storage."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F
import trimesh

from ..config import digest
from ..data import atomic_json, load_manifest
from ..geometry import sample_surface
from ..runtime import autocast_context, hardware_report
from .config import DecoderConfig
from .geometry import solid_occupancy
from .io import atomic_array, file_sha256, load_frozen_jepa, extraction_signature


def _cache_source_hash():
    directory = Path(__file__).parent
    return digest({name: file_sha256(directory / name) for name in ['cache.py', 'geometry.py', 'io.py']})


def prepare_cache(data, checkpoint, output, config=DecoderConfig(), verification=False):
    data, output = Path(data), Path(output)
    if not torch.cuda.is_available() and not verification:
        raise RuntimeError('Feature extraction belongs in the Colab GPU runtime')
    if verification and config.cache_queries > 512:
        raise ValueError('CPU verification query cache is limited to512 points/object')
    device = torch.device('cpu' if verification else 'cuda')
    manifest = load_manifest(data)
    if verification and len(manifest['objects']) > 12:
        raise ValueError('CPU verification is limited to12 tiny objects')
    model, source = load_frozen_jepa(checkpoint, manifest['hash'], device, verification)
    metadata = dict(version=1, data_hash=manifest['hash'], **source, cache_queries=config.cache_queries,
                    query_seed=config.seed, label_source='exact_procedural_64gon_solid',
                    source_hash=_cache_source_hash(), extraction=extraction_signature(device),
                    objects=manifest['objects'], verification_only=verification)
    metadata['hash'] = digest(metadata)
    output.mkdir(parents=True, exist_ok=True)
    path = output / 'manifest.json'
    if path.exists() and json.loads(path.read_text())['hash'] != metadata['hash']:
        raise ValueError('Frozen cache configuration, source or dataset differs; use a new directory')
    atomic_json(path, metadata)
    atomic_json(output / 'hardware.json', hardware_report())
    started = time.monotonic()
    for number, obj in enumerate(manifest['objects'], 1):
        folder = output / obj['id'];marker = folder / 'record.json'
        if marker.exists():
            record = json.loads(marker.read_text())
            if record.get('cache_hash') == metadata['hash'] and all(
                    (folder / name).is_file() and file_sha256(folder / name) == sha for name, sha in record['files'].items()):
                print(f'[cache] {number}/{len(manifest["objects"])} {obj["id"]}: reused', flush=True)
                continue
        print(f'[cache] {number}/{len(manifest["objects"])} {obj["id"]}: teacher features and occupancy labels', flush=True)
        with np.load(data / obj['id'] / 'full.npz', allow_pickle=False) as arrays:
            full = arrays['full'];mesh = trimesh.Trimesh(vertices=arrays['vertices'], faces=arrays['faces'], process=False)
        with torch.no_grad(), autocast_context(device):
            features = model.teacher([torch.as_tensor(full, device=device)])[0][0]
        features = F.layer_norm(features.float(), (model.config.width,)).cpu().numpy()
        rng = np.random.default_rng(int(digest([obj['id'], config.seed, 'decoder_queries'])[:8], 16))
        uniform_count = config.cache_queries // 2
        uniform = rng.uniform(model.config.grid.lower, model.config.grid.upper, (uniform_count, 3))
        near = sample_surface(mesh, config.cache_queries - uniform_count, obj['sample_seed'] + config.seed)
        near = near + rng.normal(0, model.config.grid.width * .5, near.shape)
        queries = np.clip(np.concatenate([uniform, near]), model.config.grid.lower, model.config.grid.upper).astype(np.float32)
        labels = solid_occupancy(obj, queries).astype(np.float32)
        for name, values in [('teacher.npy', features), ('queries.npy', queries), ('occupancy.npy', labels)]:
            atomic_array(folder / name, values)
        atomic_json(marker, dict(cache_hash=metadata['hash'], files={name:file_sha256(folder/name)
                    for name in ['teacher.npy','queries.npy','occupancy.npy']}, inside_fraction=float(labels.mean())))
    records={obj['id']:json.loads((output/obj['id']/'record.json').read_text())['files'] for obj in manifest['objects']}
    atomic_json(output / 'ready.json', dict(cache_hash=metadata['hash'], objects=len(manifest['objects']),
                records=records,content_hash=digest(records),elapsed_seconds=time.monotonic()-started))
    print(f'[cache] Complete in {(time.monotonic()-started)/60:.1f}min. JEPA weights frozen; cache stays local.', flush=True)
    return metadata


class FeatureRecords:
    def __init__(self, root, split):
        self.root = Path(root)
        self.manifest = json.loads((self.root/'manifest.json').read_text())
        ready = json.loads((self.root/'ready.json').read_text())
        if (ready['cache_hash'] != self.manifest['hash'] or
            digest({k:v for k,v in self.manifest.items() if k!='hash'}) != self.manifest['hash']):
            raise ValueError('Cache manifest hash/ready mismatch')
        self.record_hashes=ready['records'];self.content_hash=ready['content_hash']
        actual={o['id']:json.loads((self.root/o['id']/'record.json').read_text())['files'] for o in self.manifest['objects']}
        if actual!=self.record_hashes or digest(actual)!=self.content_hash:
            raise ValueError('Cache content hash differs; rerun cache preparation or use matching features')
        self.objects = [o for o in self.manifest['objects'] if o['split'] == split]
        if not self.objects:raise ValueError('No objects for requested split')
        self.arrays = {}

    def get(self, obj):
        if obj['id'] not in self.arrays:
            folder = self.root/obj['id']
            record=json.loads((folder/'record.json').read_text())
            names={'teacher.npy','queries.npy','occupancy.npy'}
            if (record.get('cache_hash')!=self.manifest['hash'] or set(record['files'])!=names or
                any(file_sha256(folder/name)!=record['files'][name] for name in names)):
                raise ValueError(f'Cache record checksum differs/corrupt: {obj["id"]}')
            self.arrays[obj['id']] = tuple(np.load(folder/name, mmap_mode='r', allow_pickle=False)
                                          for name in ['teacher.npy','queries.npy','occupancy.npy'])
        return self.arrays[obj['id']]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True);p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--cache-queries',type=int,default=16384)
    p.add_argument('--verify-cpu', action='store_true')
    args=p.parse_args();torch.set_num_threads(2)
    prepare_cache(args.data,args.checkpoint,args.output,DecoderConfig(cache_queries=args.cache_queries),args.verify_cpu)


if __name__ == '__main__':main()
