import importlib.util
import json

import pytest
import torch

from test_decoder_pipeline import mini_inputs,small_config
from test_encoder_comparison import comparison_inputs


def module():
    assert importlib.util.find_spec('object_grid_jepa.predictor_comparison.evaluate'), 'Three-way evaluation missing'
    from object_grid_jepa.predictor_comparison import evaluate
    return evaluate


def test_three_contrasts_are_matched_by_object_view_and_clustered():
    evaluate=module();rows=[]
    for obj,view,random in [('a',0,3.),('a',1,3.),('b',0,9.)]:
        for arm,value,iou in [('jepa',1.,.7),('random',random,.4),('predictor',.5,.8)]:
            rows.append(dict(object_id=obj,view_id=str(view),input_mode='partial',arm=arm,
                             surface_mean_mm=value,full_iou=iou,hidden_iou=None if obj=='b' else iou))
    gains=evaluate.paired_gains(rows)
    assert set(gains)=={'jepa_vs_random','predictor_vs_jepa','predictor_vs_random'}
    assert gains['jepa_vs_random']['partial']['surface_mean_mm']['mean']==5.
    assert gains['predictor_vs_jepa']['partial']['surface_mean_mm']['mean']==.5
    assert gains['predictor_vs_random']['partial']['surface_mean_mm']['mean']==5.5
    v=gains['predictor_vs_jepa']['partial']['hidden_iou']
    assert v['mean']==pytest.approx(.1) and v['objects']==1 and v['paired_cases']==2 and v['undefined_pairs']==1
    with pytest.raises(ValueError,match='pair|matched'):evaluate.paired_gains(rows[:-1])
    with pytest.raises(ValueError,match='Duplicate'):evaluate.paired_gains(rows+[rows[0]])


def test_three_pathway_geometry_evaluation_and_artifact_resume(tmp_path,comparison_inputs):
    evaluate=module()
    from object_grid_jepa.predictor_comparison import cache,train,common
    data,_,checkpoint=comparison_inputs;cfg=small_config();root=tmp_path/'cache';runs=tmp_path/'runs';out=tmp_path/'evaluation'
    cache.prepare_cache(data,checkpoint,root,cfg,verification=True);train.train_decoders(root,runs,cfg,verification=True)
    report=evaluate.evaluate_comparison(data,checkpoint,root,runs,out,cfg,verification=True)
    assert report['test_objects']==3 and report['verification_only']
    for arm in common.ARMS:
        assert report['arms'][arm]['full']['cases']==3 and report['arms'][arm]['partial']['cases']==3
    assert report['gains']['predictor_vs_jepa']['partial']['surface_mean_mm']['paired_cases']==3
    assert report['protocol']['token_policies']==common.TOKEN_POLICIES
    figures=list((out/'figures').glob('*.png'));assert len(figures)==6
    rows=[json.loads(x) for x in (out/'cases.jsonl').read_text().splitlines()];assert len(rows)==18
    text=(out/'results.md').read_text().lower()
    assert 'observed' in text and 'all grid' in text and 'f-score' in text and 'all three decoders' in text
    before=(out/'cases.jsonl').read_bytes();figure=figures[0];png=figure.read_bytes();figure.write_bytes(b'corrupted')
    evaluate.evaluate_comparison(data,checkpoint,root,runs,out,cfg,verification=True)
    assert figure.read_bytes()==png and (out/'cases.jsonl').read_bytes()==before
    # A foreign/changed case envelope is not trusted even when artifacts exist.
    target=next((out/'cases').glob('*.json'));payload=json.loads(target.read_text());payload['rows'][0]['full_iou']=-1
    target.write_text(json.dumps(payload))
    evaluate.evaluate_comparison(data,checkpoint,root,runs,out,cfg,verification=True)
    assert (out/'cases.jsonl').read_bytes()==before
    # Third arm must also finish its full budget.
    state=torch.load(runs/'predictor'/'last.pt',weights_only=False);state['step']-=1;torch.save(state,runs/'predictor'/'last.pt')
    with pytest.raises(ValueError,match='complete'):evaluate.evaluate_comparison(data,checkpoint,root,runs,tmp_path/'bad',cfg,verification=True)


def test_predictor_head_selection_identity_is_checked(tmp_path,comparison_inputs):
    evaluate=module()
    from object_grid_jepa.predictor_comparison import cache,train
    data,_,checkpoint=comparison_inputs;cfg=small_config();root=tmp_path/'cache';runs=tmp_path/'runs'
    cache.prepare_cache(data,checkpoint,root,cfg,verification=True);train.train_decoders(root,runs,cfg,verification=True)
    selection=runs/'predictor'/'selection.json';value=json.loads(selection.read_text());value['validation_bce']+=1;selection.write_text(json.dumps(value))
    with pytest.raises(ValueError,match='select|minimum'):evaluate.evaluate_comparison(data,checkpoint,root,runs,tmp_path/'out',cfg,verification=True)


@pytest.mark.parametrize('field,value',[('steps',1),('seed',18)])
def test_smoke_or_different_seed_heads_cannot_qualify_for_requested_main_protocol(tmp_path,comparison_inputs,field,value):
    from dataclasses import replace
    evaluate=module()
    from object_grid_jepa.predictor_comparison import cache,train
    data,_,checkpoint=comparison_inputs;cfg=small_config();root=tmp_path/'cache';runs=tmp_path/'smoke_runs'
    cache.prepare_cache(data,checkpoint,root,cfg,verification=True)
    train.train_decoders(root,runs,replace(cfg,**{field:value}),verification=True)
    with pytest.raises(ValueError,match='requested.*training|training.*protocol|budget'):
        evaluate.evaluate_comparison(data,checkpoint,root,runs,tmp_path/'out',cfg,verification=True)


def test_geometry_dependency_change_blocks_old_case_reuse_but_query_chunk_can_change(tmp_path,comparison_inputs,monkeypatch):
    from dataclasses import replace
    evaluate=module()
    from object_grid_jepa.predictor_comparison import cache,train
    data,_,checkpoint=comparison_inputs;cfg=small_config();root=tmp_path/'cache';runs=tmp_path/'runs';out=tmp_path/'out'
    cache.prepare_cache(data,checkpoint,root,cfg,verification=True);train.train_decoders(root,runs,cfg,verification=True)
    report=evaluate.evaluate_comparison(data,checkpoint,root,runs,out,cfg,verification=True)
    assert 'assessment_runtime' in report['protocol'], 'Geometry dependencies must bind the assessment protocol'
    signature=report['protocol']['assessment_runtime']
    assert {'scikit-image','trimesh','rtree','scipy','matplotlib','pillow'}<=set(signature)
    # Decoding chunk size is an evaluation option, not a decoder training budget.
    evaluate.evaluate_comparison(data,checkpoint,root,runs,tmp_path/'chunked',replace(cfg,query_chunk=32),verification=True)
    monkeypatch.setattr(evaluate,'assessment_signature',lambda:dict(signature,**{'scikit-image':'changed-version'}))
    with pytest.raises(ValueError,match='protocol differs'):
        evaluate.evaluate_comparison(data,checkpoint,root,runs,out,cfg,verification=True)
