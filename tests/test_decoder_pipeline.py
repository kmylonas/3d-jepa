import copy
import importlib.util
import json
from pathlib import Path
import zipfile

import numpy as np
import pytest
import torch

from object_grid_jepa.config import DataConfig, GridConfig, ModelConfig, digest
from object_grid_jepa.data import atomic_json, generate_dataset, make_manifest
from object_grid_jepa.model import GridJEPA
from object_grid_jepa.decoding.config import DecoderConfig
from object_grid_jepa.decoding.model import LocalOccupancyDecoder


def pipeline():
    for name in ['io', 'cache', 'train']:
        assert importlib.util.find_spec('object_grid_jepa.decoding.' + name) is not None, f'Decoder {name} pipeline is missing'
    from object_grid_jepa.decoding import io, cache, train
    return io, cache, train


@pytest.fixture
def mini_inputs(tmp_path):
    manifest = make_manifest(DataConfig(per_family=3, full_points=128, partial_points=64, image_size=16))
    manifest['training_views'] = manifest['training_views'][:1]
    manifest['evaluation_views'] = manifest['evaluation_views'][:1]
    manifest['hash'] = digest({k: v for k, v in manifest.items() if k != 'hash'})
    data = tmp_path / 'data'
    generate_dataset(data, manifest)
    # The legacy audit assumes24/48 views. This controlled fixture declares1/2.
    audit = json.loads((data / 'dataset_audit.json').read_text())
    audit.update(complete=True, expected_views=audit['cached_views'])
    atomic_json(data / 'dataset_audit.json', audit)
    cfg = ModelConfig(grid=GridConfig(size=4), width=24, depth=1, predictor_width=24, predictor_depth=1)
    torch.manual_seed(2)
    model = GridJEPA(cfg)
    from dataclasses import asdict
    checkpoint = tmp_path / 'jepa.pt'
    torch.save(dict(model=model.state_dict(), model_config=asdict(cfg), step=2,
                    run=dict(data_hash=manifest['hash'], condition='mixed', verification_only=True, smoke=False,
                             source_hash=__import__('object_grid_jepa.train',fromlist=['source_hash']).source_hash())), checkpoint)
    return data, manifest, checkpoint


def small_config():
    return DecoderConfig(hidden=16, depth=1, steps=2, objects_per_step=1,
                         queries_per_object=32, cache_queries=256, validate_every=1,
                         mesh_resolution=8, test_views=1, surface_samples=64, query_chunk=64)


def test_archives_restore_original_manifest_and_reject_unsafe_paths(tmp_path, mini_inputs):
    io, _, _ = pipeline()
    data, manifest, checkpoint = mini_inputs
    data_zip = tmp_path / 'data.zip'
    with zipfile.ZipFile(data_zip, 'w') as z:
        for path in data.rglob('*'):
            if path.is_file(): z.write(path, path.relative_to(data))
    result_zip = tmp_path / 'results.zip'
    with zipfile.ZipFile(result_zip, 'w') as z:z.write(checkpoint, 'runs/mixed/best.pt')
    restored = io.restore_inputs(data_zip, result_zip, tmp_path / 'restored', verification=True)
    assert json.loads((restored['data'] / 'manifest.json').read_text()) == manifest
    assert restored['checkpoint'].read_bytes() == checkpoint.read_bytes()
    io.restore_inputs(data_zip, result_zip, tmp_path / 'restored', verification=True)
    bad = tmp_path / 'bad.zip'
    with zipfile.ZipFile(bad, 'w') as z:z.writestr('../escape.json', '{}')
    with pytest.raises(ValueError, match='Unsafe|unsafe|path'):
        io.safe_extract(bad, tmp_path / 'bad')
    assert not (tmp_path / 'escape.json').exists()


def test_jepa_is_frozen_cache_matches_teacher_and_stale_cache_is_rejected(tmp_path, mini_inputs):
    io, cache, _ = pipeline()
    data, manifest, checkpoint = mini_inputs
    model, _ = io.load_frozen_jepa(checkpoint, manifest['hash'], 'cpu', verification=True)
    assert not model.training and all(not p.requires_grad for p in model.parameters())
    before = {k: v.clone() for k, v in model.state_dict().items()}
    cache_dir = tmp_path / 'cache'
    metadata = cache.prepare_cache(data, checkpoint, cache_dir, small_config(), verification=True)
    obj = manifest['objects'][0]
    features = np.load(cache_dir / obj['id'] / 'teacher.npy')
    with np.load(data / obj['id'] / 'full.npz') as z:full = torch.from_numpy(z['full'])
    with torch.no_grad():expected = torch.nn.functional.layer_norm(model.teacher([full])[0][0], (24,))
    np.testing.assert_allclose(features, expected.numpy(), atol=1e-6)
    assert metadata['data_hash'] == manifest['hash'] and metadata['verification_only']
    for key, value in model.state_dict().items():torch.testing.assert_close(value, before[key], rtol=0, atol=0)
    changed = DecoderConfig(**{**small_config().__dict__, 'cache_queries': 512})
    with pytest.raises(ValueError, match='differs|mismatch|different'):
        cache.prepare_cache(data, checkpoint, cache_dir, changed, verification=True)
    with pytest.raises(ValueError, match='dataset|manifest'):
        io.load_frozen_jepa(checkpoint, 'wrong', 'cpu', verification=True)


def test_decoder_checkpoint_restores_next_update_exactly(tmp_path):
    _, _, train = pipeline()
    torch.manual_seed(11)
    model = LocalOccupancyDecoder(GridConfig(size=4), feature_width=6, hidden=16, depth=1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    features = torch.randn(32, 6)
    queries = torch.rand(32, 3) * .12 - .06
    labels = (queries[:, 0] > 0).float()
    batch = (features, queries, labels)
    train.decoder_step(model, optimizer, batch)
    checkpoint = tmp_path / 'last.pt'
    rng = np.random.default_rng(8)
    train.save_checkpoint(checkpoint, model, optimizer, rng, 1, {'data_hash': 'abc'}, best=.2)
    expected_random = rng.random(4)
    train.decoder_step(model, optimizer, batch)
    clone = LocalOccupancyDecoder(GridConfig(size=4), feature_width=6, hidden=16, depth=1)
    other = torch.optim.AdamW(clone.parameters(), lr=.001)
    state, restored_rng = train.load_checkpoint(checkpoint, clone, other, {'data_hash': 'abc'})
    assert state['step'] == 1
    np.testing.assert_array_equal(restored_rng.random(4), expected_random)
    train.decoder_step(clone, other, batch)
    for a, b in zip(model.parameters(), clone.parameters()):torch.testing.assert_close(a, b, rtol=0, atol=0)
    with pytest.raises(ValueError, match='differs|mismatch|different'):
        train.load_checkpoint(checkpoint, clone, other, {'data_hash': 'changed'})


def test_tiny_cpu_run_is_tagged_and_resumes_without_changing_jepa(tmp_path, mini_inputs):
    io, cache, train = pipeline()
    data, _, checkpoint = mini_inputs
    before = io.file_sha256(checkpoint)
    config = small_config()
    cache.prepare_cache(data, checkpoint, tmp_path / 'cache', config, verification=True)
    report = train.train_decoder(tmp_path / 'cache', tmp_path / 'run', config, verification=True)
    assert report['step'] == 2 and report['verification_only']
    assert (tmp_path / 'run' / 'best.pt').is_file()
    history = (tmp_path / 'run' / 'history.jsonl').read_text()
    train.train_decoder(tmp_path / 'cache', tmp_path / 'run', config, resume=True, verification=True)
    assert (tmp_path / 'run' / 'history.jsonl').read_text() == history
    assert io.file_sha256(checkpoint) == before


def test_cache_reader_rejects_tampered_metadata_and_feature_bytes(tmp_path, mini_inputs):
    io, cache, _ = pipeline()
    data, _, checkpoint = mini_inputs
    root=tmp_path/'cache'
    cache.prepare_cache(data,checkpoint,root,small_config(),verification=True)
    manifest_path=root/'manifest.json';original=manifest_path.read_text()
    manifest=json.loads(original);manifest['feature_width']=777;atomic_json(manifest_path,manifest)
    with pytest.raises(ValueError,match='hash|manifest'):
        cache.FeatureRecords(root,'train')
    manifest_path.write_text(original)
    records=cache.FeatureRecords(root,'train');obj=records.objects[0]
    path=root/obj['id']/'teacher.npy';features=np.load(path);features[0,0]+=1;np.save(path,features)
    with pytest.raises(ValueError,match='checksum|corrupt|differs'):
        records.get(obj)


def test_backbone_source_mismatch_refused(tmp_path, mini_inputs):
    io, _, _ = pipeline()
    _, manifest, checkpoint = mini_inputs
    state=torch.load(checkpoint,weights_only=False);state['run']['source_hash']='wrong-legacy-source'
    torch.save(state,checkpoint)
    with pytest.raises(ValueError,match='source'):
        io.load_frozen_jepa(checkpoint,manifest['hash'],'cpu',verification=True)


def test_regenerated_feature_bytes_change_cache_identity_and_refuse_resume(tmp_path, mini_inputs):
    io, cache, train = pipeline()
    data, _, checkpoint=mini_inputs;root=tmp_path/'cache';config=small_config();run=tmp_path/'run'
    metadata=cache.prepare_cache(data,checkpoint,root,config,verification=True)
    train.train_decoder(root,run,config,verification=True)
    obj=metadata['objects'][0];path=root/obj['id']/'teacher.npy'
    features=np.load(path);features[0,0]+=.001;np.save(path,features)
    marker=root/obj['id']/'record.json';record=json.loads(marker.read_text())
    record['files']['teacher.npy']=io.file_sha256(path);atomic_json(marker,record)
    # Simulate a legitimately regenerated, internally consistent feature record.
    cache.prepare_cache(data,checkpoint,root,config,verification=True)
    with pytest.raises(ValueError,match='differs|mismatch|different'):
        train.train_decoder(root,run,config,resume=True,verification=True)


def test_restore_refuses_current_incomplete_zip_even_if_old_files_exist(tmp_path, mini_inputs):
    io, _, _=pipeline();data, _, checkpoint=mini_inputs
    archive=tmp_path/'data.zip';results=tmp_path/'results.zip';work=tmp_path/'restored'
    paths=[p for p in data.rglob('*') if p.is_file()]
    def pack(exclude=None):
        with zipfile.ZipFile(archive,'w') as z:
            for p in paths:
                if p!=exclude:z.write(p,p.relative_to(data))
    pack()
    with zipfile.ZipFile(results,'w') as z:z.write(checkpoint,'runs/mixed/best.pt')
    io.restore_inputs(archive,results,work,verification=True)
    missing=next(data.rglob('eval_*.npz'));pack(missing)
    with pytest.raises(ValueError,match='missing|Incomplete'):
        io.restore_inputs(archive,results,work,verification=True)


def test_same_sized_archive_is_copied_by_content_and_drive_provenance_is_preserved(tmp_path):
    io, _, _=pipeline()
    copy=getattr(io,'copy_archive',None);persist=getattr(io,'persist_provenance',None)
    assert callable(copy) and callable(persist)
    source=tmp_path/'source.zip';destination=tmp_path/'copy.zip'
    source.write_bytes(b'new');destination.write_bytes(b'old')
    copy(source,destination)
    assert destination.read_bytes()==b'new'
    record=tmp_path/'drive'/'source.json'
    persist({'commit':'old'},record)
    with pytest.raises(ValueError,match='provenance|differs|revision'):
        persist({'commit':'new'},record)
    assert json.loads(record.read_text())=={'commit':'old'}
