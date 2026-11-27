"""Restore the user's own archives and freeze the original mixed checkpoint."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path, PurePosixPath
import stat
import shutil
import zipfile
import zlib

import numpy as np
import torch

from ..config import model_config
from ..data import atomic_json, load_manifest
from ..model import GridJEPA


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):digest.update(block)
    return digest.hexdigest()


def safe_extract(archive, destination, selected=None):
    destination = Path(destination).resolve()
    with zipfile.ZipFile(archive) as bundle:
        names = bundle.namelist()
        if len(names) != len(set(names)) or len(names) > 30000:
            raise ValueError('Duplicate paths or too many archive entries')
        if sum(i.file_size for i in bundle.infolist()) > 2 * 2**30:
            raise ValueError('Archive exceeds the pilot2GiB extraction limit')
        for info in bundle.infolist():
            path = PurePosixPath(info.filename)
            target = (destination / info.filename).resolve()
            if path.is_absolute() or '..' in path.parts or not target.is_relative_to(destination) or stat.S_ISLNK(info.external_attr >> 16):
                raise ValueError('Unsafe archive path')
        if selected is not None and not set(selected).issubset(names):
            raise ValueError('Required mixed-model checkpoint missing from results archive')
        destination.mkdir(parents=True, exist_ok=True)
        for number, info in enumerate(bundle.infolist(), 1):
            if info.is_dir() or (selected is not None and info.filename not in selected):continue
            target = destination / info.filename
            raw = bundle.read(info)  # Verifies the source ZIP CRC before use.
            if target.is_file() and target.stat().st_size == info.file_size:
                if zlib.crc32(target.read_bytes()) & 0xffffffff == info.CRC:continue
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_suffix(target.suffix + '.tmp')
            temporary.write_bytes(raw);temporary.replace(target)
            if number % 2000 == 0:print(f'[restore] {number}/{len(names)} entries checked/restored', flush=True)
    return destination


def restore_inputs(dataset_zip, results_zip, work, verification=False):
    work = Path(work).resolve();work.mkdir(parents=True, exist_ok=True)
    print('[restore] Restoring the archived dataset without regenerating its manifest', flush=True)
    with zipfile.ZipFile(dataset_zip) as bundle:
        names=set(bundle.namelist())
        if not {'manifest.json','dataset_audit.json'}.issubset(names):
            raise ValueError('Incomplete dataset archive: missing manifest/audit')
        archived_manifest=json.loads(bundle.read('manifest.json'))
        expected={'manifest.json','dataset_audit.json'}
        for obj in archived_manifest['objects']:
            expected.add(f'{obj["id"]}/full.npz')
            views=archived_manifest['evaluation_views']
            if obj['split']=='train':views=archived_manifest['training_views']+views
            expected.update(f'{obj["id"]}/{view["id"]}.npz' for view in views)
        missing=sorted(expected-names)
        if missing:raise ValueError(f'Incomplete dataset archive: missing {missing[:5]}')
    data = safe_extract(dataset_zip, work / 'data')
    manifest = load_manifest(data)
    audit = json.loads((data / 'dataset_audit.json').read_text())
    if audit['data_hash'] != manifest['hash'] or not audit['complete']:
        raise ValueError('Dataset archive audit/manifest mismatch or incomplete generation')
    if not verification and audit['views_below128_points']:
        raise ValueError('Dataset archive contains invalid camera views')
    result = safe_extract(results_zip, work / 'jepa_source', selected={'runs/mixed/best.pt'})
    checkpoint = result / 'runs/mixed/best.pt'
    atomic_json(work / 'input_archives.json', dict(dataset_sha256=file_sha256(dataset_zip),
                results_sha256=file_sha256(results_zip), data_hash=manifest['hash'],
                jepa_checkpoint_sha256=file_sha256(checkpoint)))
    print(f'[restore] Ready: {len(manifest["objects"])} objects; dataset hash {manifest["hash"][:12]}', flush=True)
    return dict(data=data, checkpoint=checkpoint)


def load_frozen_jepa(checkpoint, data_hash, device, verification=False):
    # Only load the user's own checkpoint produced by this project's trainer.
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    from ..train import source_hash
    if state['run'].get('source_hash') != source_hash():
        raise ValueError('Legacy JEPA source differs from the saved checkpoint; use its compatible source')
    if state['run']['data_hash'] != data_hash:raise ValueError('JEPA checkpoint dataset manifest mismatch')
    if state['run']['condition'] != 'mixed' or state['run'].get('smoke', False):
        raise ValueError('Use the completed mixed pilot checkpoint, not a smoke model')
    if state['run'].get('verification_only') and not verification:
        raise ValueError('CPU verification checkpoints are not pilot models')
    config = model_config(state['model_config'])
    if verification and (config.grid.size > 4 or config.width > 24):
        raise ValueError('CPU verification requires a tiny backbone, not the scientific pilot')
    model = GridJEPA(config)
    model.load_state_dict(state['model'], strict=True)
    model.requires_grad_(False).eval().to(device)
    metadata = dict(checkpoint_sha256=file_sha256(checkpoint), checkpoint_step=state['step'],
                    grid=asdict(config.grid), feature_width=config.width, legacy_source_hash=source_hash())
    return model, metadata



def extraction_signature(device):
    """Numerical extraction context; exclude free-memory/clock/temporary paths."""
    from ..runtime import cuda_precision
    device=torch.device(device)
    return dict(device=device.type, torch=str(torch.__version__), numpy=np.__version__,
                cuda_version=torch.version.cuda if device.type=='cuda' else None,
                gpu=torch.cuda.get_device_name(device) if device.type=='cuda' else None,
                capability=list(torch.cuda.get_device_capability(device)) if device.type=='cuda' else None,
                precision=cuda_precision() if device.type=='cuda' else 'float32',
                matmul_precision=torch.get_float32_matmul_precision(),
                tf32=torch.backends.cuda.matmul.allow_tf32 if device.type=='cuda' else False)


def atomic_array(path, values):
    path = Path(path);path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('wb') as stream:np.save(stream, values, allow_pickle=False)
    temporary.replace(path)


def decoder_source_hash():
    directory = Path(__file__).parent
    digest = hashlib.sha256()
    for path in sorted(directory.glob('*.py')):
        digest.update(path.name.encode());digest.update(path.read_bytes())
    return digest.hexdigest()



def persist_provenance(value, destination):
    """Never overwrite the identity of an existing Drive experiment."""
    destination=Path(destination)
    if destination.exists() and json.loads(destination.read_text())!=value:
        raise ValueError(f'Existing provenance differs: {destination}. Keep its recorded revision/inputs, or choose a new output folder.')
    atomic_json(destination,value)


def copy_archive(source, destination):
    source,destination=Path(source),Path(destination)
    expected=file_sha256(source)
    if destination.exists() and file_sha256(destination)==expected:return destination
    destination.parent.mkdir(parents=True,exist_ok=True)
    temporary=destination.with_suffix('.tmp')
    print(f'[restore] Copying {source.name}; verifying SHA256',flush=True)
    shutil.copy2(source,temporary)
    if file_sha256(temporary)!=expected:raise ValueError('Archive copy checksum differs; retry before using it')
    temporary.replace(destination)
    return destination


def main():
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset-zip',type=Path,required=True)
    p.add_argument('--results-zip',type=Path,required=True)
    p.add_argument('--work',type=Path,required=True)
    args=p.parse_args();restore_inputs(args.dataset_zip,args.results_zip,args.work)


if __name__=='__main__':main()
