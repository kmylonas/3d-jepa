import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from test_decoder_pipeline import mini_inputs,small_config


def modules():
    assert importlib.util.find_spec('object_grid_jepa.encoder_comparison'),'Matched encoder comparison is missing'
    from object_grid_jepa.encoder_comparison import common,cache,train
    return common,cache,train


@pytest.fixture
def comparison_inputs(mini_inputs):
    data,manifest,checkpoint=mini_inputs
    state=torch.load(checkpoint,weights_only=False)
    state['run']['seed']=2
    # Simulate pretraining changing final student weights from its seed2 initialization.
    state['model']['student.blocks.0.qkv.weight']*=.5
    torch.save(state,checkpoint)
    return data,manifest,checkpoint


def test_random_encoder_is_original_initialization_and_both_encoders_stay_frozen(comparison_inputs):
    common,_,_=modules();_,manifest,checkpoint=comparison_inputs
    encoders,meta=common.load_encoders(checkpoint,manifest['hash'],'cpu',verification=True)
    assert meta['encoder_seed']==2
    from object_grid_jepa.config import model_config
    from object_grid_jepa.model import GridJEPA
    state=torch.load(checkpoint,weights_only=False)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(2);initial=GridJEPA(model_config(state['model_config'])).student
    assert common.state_hash(initial.state_dict())==common.state_hash(encoders['random'].state_dict())
    assert common.state_hash(encoders['jepa'].state_dict())!=common.state_hash(encoders['random'].state_dict())
    again,_=common.load_encoders(checkpoint,manifest['hash'],'cpu',verification=True)
    assert common.state_hash(again['random'].state_dict())==meta['encoder_hashes']['random']
    assert all(not p.requires_grad and not e.training for e in encoders.values() for p in e.parameters())


def test_paired_cache_shares_exact_queries_and_geometry_targets_and_rejects_corruption(tmp_path,comparison_inputs):
    common,cache,_=modules();data,manifest,checkpoint=comparison_inputs;root=tmp_path/'cache';cfg=small_config()
    meta=cache.prepare_cache(data,checkpoint,root,cfg,verification=True)
    left=cache.Records(root,'jepa','train');right=cache.Records(root,'random','train');obj=left.objects[0]
    a,q,y=left.get(obj);b,r,z=right.get(obj)
    np.testing.assert_array_equal(q,r);np.testing.assert_array_equal(y,z)
    assert not np.allclose(a,b)
    assert meta['training_input']=='full_cloud' and meta['shared_supervision']
    # Match the exact query schedule of the preceding student readout.
    from object_grid_jepa.student_readout.cache import prepare_cache,Records
    prepare_cache(data,checkpoint,tmp_path/'previous_cache',cfg,verification=True)
    _,old_q,old_y=Records(tmp_path/'previous_cache','train').get(obj)
    np.testing.assert_array_equal(q,old_q);np.testing.assert_array_equal(y,old_y)
    file=root/obj['id']/'random.npy';bad=np.load(file);bad[0,0]+=1;np.save(file,bad)
    with pytest.raises(ValueError,match='checksum|corrupt|differs'):cache.Records(root,'random','train').get(obj)


def test_heads_start_identically_and_train_with_matched_schedule_and_resume(tmp_path,comparison_inputs):
    common,cache,train=modules();data,_,checkpoint=comparison_inputs;root=tmp_path/'cache';run=tmp_path/'runs';cfg=small_config()
    before=common.file_sha256(checkpoint)
    cache.prepare_cache(data,checkpoint,root,cfg,verification=True)
    train.train_decoders(root,run,cfg,verification=True)
    states={arm:torch.load(run/arm/'best.pt',weights_only=False) for arm in ['jepa','random']}
    a,b=(states[arm]['run'] for arm in ['jepa','random'])
    assert a['initial_decoder_hash']==b['initial_decoder_hash'] and a['config']==b['config']
    assert a['supervision_hash']==b['supervision_hash'] and a['batch_seed']==b['batch_seed']
    assert a['encoder_pretrained'] and not b['encoder_pretrained']
    assert not a['encoder_finetuned'] and not b['encoder_finetuned']
    assert common.file_sha256(checkpoint)==before
    histories={arm:(run/arm/'history.jsonl').read_bytes() for arm in states}
    train.train_decoders(root,run,cfg,verification=True)
    assert all((run/arm/'history.jsonl').read_bytes()==histories[arm] for arm in states)
    bad=torch.load(run/'random'/'last.pt',weights_only=False);bad['run']['encoder_hash']='different'
    torch.save(bad,run/'random'/'last.pt')
    with pytest.raises(ValueError,match='differs|mismatch'):train.train_decoders(root,run,cfg,verification=True)


def test_training_refuses_changed_runtime_and_cache_source(tmp_path,comparison_inputs,monkeypatch):
    _,cache,train=modules();data,_,checkpoint=comparison_inputs;root=tmp_path/'cache';cfg=small_config()
    cache.prepare_cache(data,checkpoint,root,cfg,verification=True)
    signature=getattr(train,'extraction_signature',None)
    assert callable(signature),'Training numerical runtime guard is missing'
    monkeypatch.setattr(train,'extraction_signature',lambda device:{'precision':'changed'})
    with pytest.raises(ValueError,match='runtime|precision'):train.train_decoders(root,tmp_path/'run',cfg,verification=True)
    monkeypatch.setattr(cache,'source_hash',lambda:'changed-cache-source')
    with pytest.raises(ValueError,match='source|mismatch'):cache.Records(root,'jepa','train')
