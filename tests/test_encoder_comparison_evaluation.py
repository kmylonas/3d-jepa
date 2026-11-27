import importlib.util
import json

import pytest

from test_encoder_comparison import comparison_inputs
from test_decoder_pipeline import mini_inputs,small_config


def module():
    assert importlib.util.find_spec('object_grid_jepa.encoder_comparison.evaluate'),'Paired geometry assessment is missing'
    from object_grid_jepa.encoder_comparison import evaluate
    return evaluate


def test_gains_are_paired_and_object_clustered_and_handle_undefined_metrics():
    evaluate=module();rows=[]
    for obj,view,trained,random in [('a',0,1.,3.),('a',1,1.,3.),('b',0,1.,9.)]:
        for arm,value in [('jepa',trained),('random',random)]:
            rows.append(dict(object_id=obj,view_id=str(view),input_mode='partial',arm=arm,
                             surface_mean_mm=value,full_iou=.8 if arm=='jepa' else .5,
                             hidden_iou=None if obj=='b' else (.8 if arm=='jepa' else .6)))
    gains=evaluate.paired_gains(rows)['partial']
    assert gains['surface_mean_mm']['mean']==5. # average object gains2 and8, not three independent views
    assert gains['surface_mean_mm']['paired_cases']==3 and gains['surface_mean_mm']['objects']==2
    assert gains['full_iou']['mean']==pytest.approx(.3)
    assert gains['hidden_iou']['paired_cases']==2 and gains['hidden_iou']['undefined_pairs']==1
    with pytest.raises(ValueError,match='pair|matched'):evaluate.paired_gains(rows[:-1])
    with pytest.raises(ValueError,match='duplicate|pair'):evaluate.paired_gains(rows+[rows[0]])


def test_tiny_matched_evaluation_has_both_arms_inputs_and_integrity_resume(tmp_path,comparison_inputs):
    evaluate=module()
    from object_grid_jepa.encoder_comparison import cache,train
    data,_,checkpoint=comparison_inputs;cfg=small_config();root=tmp_path/'cache';runs=tmp_path/'runs';out=tmp_path/'evaluation'
    cache.prepare_cache(data,checkpoint,root,cfg,verification=True);train.train_decoders(root,runs,cfg,verification=True)
    report=evaluate.evaluate_comparison(data,checkpoint,root,runs,out,cfg,verification=True)
    assert report['verification_only'] and report['test_objects']==3
    for arm in ['jepa','random']:
        assert report['arms'][arm]['full']['cases']==3 and report['arms'][arm]['partial']['cases']==3
    assert report['gains']['full']['surface_mean_mm']['paired_cases']==3
    assert len(list((out/'figures').glob('*.png')))==6
    assert 'both decoders' in (out/'results.md').read_text().lower()
    before=(out/'cases.jsonl').read_bytes()
    figure=next((out/'figures').glob('*.png'));original=figure.read_bytes();figure.write_bytes(b'')
    evaluate.evaluate_comparison(data,checkpoint,root,runs,out,cfg,verification=True)
    assert figure.read_bytes()==original and (out/'cases.jsonl').read_bytes()==before
    # One head from a different fitting procedure is not a matched comparison.
    import torch
    state=torch.load(runs/'random'/'best.pt',weights_only=False);state['run']['batch_seed']+=1;torch.save(state,runs/'random'/'best.pt')
    with pytest.raises(ValueError,match='matched|schedule|configuration'):
        evaluate.evaluate_comparison(data,checkpoint,root,runs,tmp_path/'bad',cfg,verification=True)


def test_inferior_checkpoint_cannot_replace_validation_selected_head(tmp_path,comparison_inputs):
    evaluate=module()
    from object_grid_jepa.encoder_comparison import cache,train
    import torch
    data,_,checkpoint=comparison_inputs;cfg=small_config();root=tmp_path/'cache';runs=tmp_path/'runs'
    cache.prepare_cache(data,checkpoint,root,cfg,verification=True);train.train_decoders(root,runs,cfg,verification=True)
    bad=torch.load(runs/'random'/'last.pt',weights_only=False)
    bad['last_entry']['validation']['bce']=bad['best']+.1
    torch.save(bad,runs/'random'/'best.pt')
    with pytest.raises(ValueError,match='select|validation|minimum'):
        evaluate.evaluate_comparison(data,checkpoint,root,runs,tmp_path/'evaluation',cfg,verification=True)


@pytest.mark.parametrize('foreign_protocol',[False,True])
def test_changed_or_foreign_case_metrics_are_recomputed(tmp_path,comparison_inputs,foreign_protocol):
    evaluate=module()
    from object_grid_jepa.encoder_comparison import cache,train
    from object_grid_jepa.config import digest
    data,_,checkpoint=comparison_inputs;cfg=small_config();root=tmp_path/'cache';runs=tmp_path/'runs';output=tmp_path/'evaluation'
    cache.prepare_cache(data,checkpoint,root,cfg,verification=True);train.train_decoders(root,runs,cfg,verification=True)
    evaluate.evaluate_comparison(data,checkpoint,root,runs,output,cfg,verification=True)
    target=next((output/'cases').glob('*.json'));payload=json.loads(target.read_text())
    rows=payload['rows'] if isinstance(payload,dict) else payload
    original=rows[0]['surface_mean_mm'];rows[0]['surface_mean_mm']+=100
    if foreign_protocol:
        if isinstance(payload,dict):
            payload['protocol_hash']='different-evaluation-protocol';payload['rows_hash']=digest(rows)
        else:rows[0]['protocol_hash']='different-evaluation-protocol'
        (output/'protocol.json').unlink()
    target.write_text(json.dumps(payload))
    evaluate.evaluate_comparison(data,checkpoint,root,runs,output,cfg,verification=True)
    repaired=json.loads(target.read_text());repaired_rows=repaired['rows'] if isinstance(repaired,dict) else repaired
    assert repaired_rows[0]['surface_mean_mm']==original
