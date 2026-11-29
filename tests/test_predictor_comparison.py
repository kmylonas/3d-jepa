import importlib.util
import json

import numpy as np
import pytest
import torch

from test_decoder_pipeline import mini_inputs,small_config
from test_encoder_comparison import comparison_inputs


def modules():
    assert importlib.util.find_spec('object_grid_jepa.predictor_comparison'), 'Three-pathway comparison missing'
    from object_grid_jepa.predictor_comparison import common,cache,train
    return common,cache,train


def test_predictor_path_uses_trained_predictor_without_teacher_and_preserves_raw_features(comparison_inputs):
    common,_,_=modules();data,manifest,checkpoint=comparison_inputs
    models,meta=common.load_pathways(checkpoint,manifest['hash'],'cpu',verification=True)
    assert common.ARMS==('jepa','random','predictor')
    assert meta['predictor_used']==dict(jepa=False,random=False,predictor=True)
    assert meta['encoder_pretrained']==dict(jepa=True,random=False,predictor=True)
    assert common.state_hash(models['jepa'].state_dict())==common.state_hash(models['predictor'].student.state_dict())
    assert all(not p.requires_grad and not m.training for m in models.values() for p in m.parameters())
    with np.load(data/manifest['objects'][0]['id']/'full.npz') as z:cloud=z['full'][:32]
    predictor=models['predictor'];calls=[]
    def forbidden(*args):raise AssertionError('Teacher must not execute')
    predictor.teacher.register_forward_hook(forbidden)
    predictor.output.register_forward_hook(lambda *args:calls.append(1))
    out=common.features_for('predictor',predictor,cloud)
    expected=predictor.infer([torch.as_tensor(cloud)])[0].detach().numpy()
    np.testing.assert_array_equal(out,expected)
    assert calls and out.shape==(predictor.config.grid.cells,predictor.config.width)
    old=meta['pathway_hashes']['predictor']
    with torch.no_grad():predictor.teacher.position.add_(1) if hasattr(predictor.teacher,'position') else next(predictor.teacher.parameters()).add_(1)
    assert common.pathway_hash('predictor',predictor)==old
    with torch.no_grad():predictor.output.bias.add_(.25)
    assert common.pathway_hash('predictor',predictor)!=old
    np.testing.assert_allclose(common.features_for('predictor',predictor,cloud),out+.25,atol=2e-6)
    # Camera input is only the supplied partial XYZ, with no hidden point expansion.
    seen=[]
    original=predictor.infer
    def capture(clouds):seen.extend(clouds);return original(clouds)
    predictor.infer=capture
    common.features_for('predictor',predictor,cloud[:7])
    np.testing.assert_array_equal(seen[0].numpy(),cloud[:7])
    assert not seen[0].requires_grad


def test_three_heads_share_targets_initialization_schedule_and_resume(tmp_path,comparison_inputs):
    common,cache,train=modules();data,manifest,checkpoint=comparison_inputs;cfg=small_config();root=tmp_path/'cache';runs=tmp_path/'runs'
    original=common.file_sha256(checkpoint)
    meta=cache.prepare_cache(data,checkpoint,root,cfg,verification=True)
    records=[cache.Records(root,a,'train') for a in common.ARMS];obj=records[0].objects[0]
    arrays=[r.get(obj) for r in records]
    for _,q,y in arrays[1:]:
        np.testing.assert_array_equal(q,arrays[0][1]);np.testing.assert_array_equal(y,arrays[0][2])
    assert not np.allclose(arrays[0][0],arrays[2][0])
    assert meta['token_policies']['predictor']=='observed_cells' and meta['token_policies']['jepa']=='all_grid_cells'
    train.train_decoders(root,runs,cfg,verification=True)
    states={a:torch.load(runs/a/'last.pt',weights_only=False) for a in common.ARMS}
    assert {s['step'] for s in states.values()}=={cfg.steps}
    for key in ['initial_decoder_hash','batch_seed','supervision_hash']:
        assert len({s['run'][key] for s in states.values()})==1
    assert all(states[a]['run']['predictor_used']==(a=='predictor') for a in common.ARMS)
    assert original==common.file_sha256(checkpoint)
    histories={a:(runs/a/'history.jsonl').read_bytes() for a in common.ARMS}
    train.train_decoders(root,runs,cfg,verification=True)
    assert all((runs/a/'history.jsonl').read_bytes()==histories[a] for a in common.ARMS)
    damaged=root/obj['id']/'predictor.npy';np.save(damaged,np.zeros_like(arrays[2][0]))
    with pytest.raises(ValueError,match='checksum|corrupt'):cache.Records(root,'predictor','train').get(obj)


def test_three_pathways_reject_changed_runtime(tmp_path,comparison_inputs,monkeypatch):
    _,cache,train=modules();data,_,checkpoint=comparison_inputs;cfg=small_config()
    cache.prepare_cache(data,checkpoint,tmp_path/'cache',cfg,verification=True)
    monkeypatch.setattr(train,'extraction_signature',lambda device:{'precision':'changed'})
    with pytest.raises(ValueError,match='runtime|precision'):train.train_decoders(tmp_path/'cache',tmp_path/'runs',cfg,verification=True)
