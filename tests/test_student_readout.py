import importlib.util
import json
import zipfile

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from test_decoder_pipeline import mini_inputs, small_config


def modules():
    assert importlib.util.find_spec('object_grid_jepa.student_readout'), 'Student encoder readout is missing'
    from object_grid_jepa.student_readout import common, cache, train
    return common,cache,train


def test_direct_student_encodes_all_cells_for_full_and_partial_without_other_networks(mini_inputs):
    common,_,_=modules();data,manifest,checkpoint=mini_inputs
    # Make teacher features identically zero so accidentally selecting EMA cannot pass.
    state=torch.load(checkpoint,weights_only=False);state['model']['teacher.norm.weight'].zero_()
    torch.save(state,checkpoint)
    encoder,meta=common.load_student(checkpoint,manifest['hash'],'cpu',verification=True)
    assert all(not p.requires_grad for p in encoder.parameters()) and not encoder.training
    obj=manifest['objects'][0]
    with np.load(data/obj['id']/'full.npz') as z:full=z['full']
    partial=full[:7]
    for cloud in [full,partial]:
        with torch.no_grad():expected,indices=encoder([torch.from_numpy(cloud)])
        actual=common.student_features(encoder,cloud)
        np.testing.assert_allclose(actual,F.layer_norm(expected[0],(24,)).numpy(),atol=1e-6)
        assert actual.shape==(64,24) and len(indices[0])==64
        assert not np.allclose(actual,0), 'EMA teacher was selected instead of the student'
    assert meta['feature_source']=='frozen_student' and meta['predictor_used'] is False
    assert not np.allclose(common.student_features(encoder,full),common.student_features(encoder,partial))


def test_archive_restoration_uses_final_last_not_selected_best(tmp_path,mini_inputs):
    common,_,_=modules();data,_,checkpoint=mini_inputs
    with zipfile.ZipFile(tmp_path/'data.zip','w') as z:
        for path in data.rglob('*'):
            if path.is_file():z.write(path,path.relative_to(data))
    best=torch.load(checkpoint,weights_only=False);best['step']=1;torch.save(best,tmp_path/'best.pt')
    with zipfile.ZipFile(tmp_path/'results.zip','w') as z:
        z.write(tmp_path/'best.pt','runs/mixed/best.pt');z.write(checkpoint,'runs/mixed/last.pt')
    restored=common.restore_inputs(tmp_path/'data.zip',tmp_path/'results.zip',tmp_path/'restored',verification=True)
    assert restored['checkpoint'].name=='last.pt'
    assert restored['checkpoint'].read_bytes()==checkpoint.read_bytes()
    info=json.loads((tmp_path/'restored/input_archives.json').read_text())
    assert info['checkpoint_member']=='runs/mixed/last.pt'


def test_student_cache_is_full_cloud_and_matches_direct_student_and_rejects_mismatch(tmp_path,mini_inputs):
    common,cache,_=modules();data,manifest,checkpoint=mini_inputs;cfg=small_config();root=tmp_path/'cache'
    meta=cache.prepare_cache(data,checkpoint,root,cfg,verification=True)
    assert meta['training_input']=='full_cloud' and meta['feature_source']=='frozen_student'
    records=cache.Records(root,'train');obj=records.objects[0];features,queries,labels=records.get(obj)
    encoder,_=common.load_student(checkpoint,manifest['hash'],'cpu',verification=True)
    with np.load(data/obj['id']/'full.npz') as z:full=z['full']
    np.testing.assert_allclose(features,common.student_features(encoder,full),atol=1e-6)
    assert queries.shape==(256,3) and set(np.unique(labels))=={0.,1.}
    assert not (root/obj['id']/'teacher.npy').exists()
    from dataclasses import replace
    with pytest.raises(ValueError,match='differs|mismatch'):
        cache.prepare_cache(data,checkpoint,root,replace(cfg,cache_queries=128),verification=True)
    path=root/obj['id']/'features.npy';changed=np.load(path);changed[0,0]+=1;np.save(path,changed)
    with pytest.raises(ValueError,match='checksum|corrupt|differs'):cache.Records(root,'train').get(obj)


def test_student_decoder_trains_only_readout_and_resumes_exact_provenance(tmp_path,mini_inputs):
    common,cache,train=modules();data,_,checkpoint=mini_inputs;cfg=small_config();root=tmp_path/'cache';run=tmp_path/'run'
    before=common.file_sha256(checkpoint)
    cache.prepare_cache(data,checkpoint,root,cfg,verification=True)
    train.train_decoder(root,run,cfg,verification=True)
    state=torch.load(run/'best.pt',weights_only=False)
    assert state['run']['training_features']=='frozen_student_full_cloud'
    assert not state['run']['predictor_used'] and not state['run']['jepa_finetuned']
    history=(run/'history.jsonl').read_bytes()
    train.train_decoder(root,run,cfg,resume=True,verification=True)
    assert (run/'history.jsonl').read_bytes()==history and common.file_sha256(checkpoint)==before
    state=torch.load(run/'last.pt',weights_only=False);state['run']['cache_content_hash']='different'
    torch.save(state,run/'last.pt')
    with pytest.raises(ValueError,match='differs|mismatch'):train.train_decoder(root,run,cfg,resume=True,verification=True)


def test_stale_feature_extraction_source_is_refused_even_before_new_training(tmp_path,mini_inputs,monkeypatch):
    _,cache,_=modules();data,_,checkpoint=mini_inputs;root=tmp_path/'cache'
    cache.prepare_cache(data,checkpoint,root,small_config(),verification=True)
    monkeypatch.setattr(cache,'source_hash',lambda:'changed-feature-implementation')
    with pytest.raises(ValueError,match='source|differs'):cache.Records(root,'train')


def test_same_resolved_source_commit_resumes_with_pinned_sha_without_rewriting_provenance(tmp_path):
    common,_,_=modules();persist=getattr(common,'persist_source_revision',None)
    assert callable(persist),'Resolved source identity guard is missing'
    record=tmp_path/'drive/source_git_revision.json'
    original=dict(repository='https://github.com/kmylonas/3d-jepa.git',commit='a'*40,requested_ref='main')
    persist(original,record);before=record.read_bytes()
    persist(dict(original,requested_ref='a'*40),record)
    assert record.read_bytes()==before
    with pytest.raises(ValueError,match='source|revision|commit'):
        persist(dict(original,commit='b'*40),record)
    assert record.read_bytes()==before


def test_incomplete_mixed_run_is_not_accepted_as_final_student(mini_inputs):
    common,_,_=modules();_,manifest,checkpoint=mini_inputs
    state=torch.load(checkpoint,weights_only=False)
    state['run'].update(steps=5000,verification_only=False);state['step']=4750
    torch.save(state,checkpoint)
    with pytest.raises(ValueError,match='final|complete|budget'):
        common.load_student(checkpoint,manifest['hash'],'cpu',verification=False)
