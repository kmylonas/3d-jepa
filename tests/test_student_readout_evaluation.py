import importlib.util
import json

import numpy as np
import pytest
import torch

from test_decoder_pipeline import mini_inputs,small_config


def evaluation():
    assert importlib.util.find_spec('object_grid_jepa.student_readout.evaluate'),'Student full/partial evaluation is missing'
    from object_grid_jepa.student_readout import evaluate
    return evaluate


def test_encoder_only_inference_needs_no_full_object_or_predictor():
    evaluation()
    from object_grid_jepa.student_readout.common import student_features
    from object_grid_jepa.config import ModelConfig,GridConfig
    class Spy(torch.nn.Module):
        def __init__(self):
            super().__init__();self.weight=torch.nn.Parameter(torch.ones(1));self.config=ModelConfig(grid=GridConfig(size=4),width=24)
        def forward(self,clouds):
            assert not torch.is_grad_enabled() and len(clouds)==1 and clouds[0].shape==(7,3)
            return [torch.ones(64,24)*self.weight],[torch.arange(64)]
    actual=student_features(Spy(),np.zeros((7,3),np.float32))
    assert actual.shape==(64,24) and np.isfinite(actual).all()


def test_full_and_partial_use_same_decoder_and_resume_restores_missing_mesh(tmp_path,mini_inputs):
    evaluate=evaluation()
    from object_grid_jepa.student_readout import cache,train
    data,_,checkpoint=mini_inputs;cfg=small_config();root=tmp_path/'cache';run=tmp_path/'run';output=tmp_path/'evaluation'
    cache.prepare_cache(data,checkpoint,root,cfg,verification=True)
    train.train_decoder(root,run,cfg,verification=True)
    report=evaluate.evaluate_decoder(data,checkpoint,root,run/'best.pt',output,cfg,verification=True)
    assert report['verification_only'] and report['test_objects']==3
    assert not report['predictor_used'] and report['feature_source']=='frozen_student'
    assert {'student_full','student_partial','mean_student','wrong_context'}.issubset(report['conditions'])
    assert report['conditions']['student_full']['cases']==3 and report['conditions']['student_partial']['cases']==3
    assert len(list((output/'figures').glob('*.png')))==6
    text=(output/'results.md').read_text()
    assert 'position' in text.lower() and 'valid cases' in text.lower()
    before=(output/'cases.jsonl').read_bytes()
    # The tiny random decoder may be empty. Remove a deliverable if a surface exists.
    meshes=list((output/'meshes').glob('*.ply'));missing=meshes[0] if meshes else None
    if missing is not None:missing.unlink()
    evaluate.evaluate_decoder(data,checkpoint,root,run/'best.pt',output,cfg,verification=True)
    assert (output/'cases.jsonl').read_bytes()==before
    if missing is not None:assert missing.is_file()


def test_positive_reconstruction_requires_mesh_deliverables_on_resume(tmp_path):
    evaluate=evaluation();case=dict(condition='student_partial',status='ok')
    check=getattr(evaluate,'case_complete',None);assert callable(check)
    assert not check(tmp_path,'box_eval_00',[case],False)
    (tmp_path/'meshes').mkdir();(tmp_path/'meshes/box_eval_00_student_partial.ply').write_bytes(b'ply\nmesh')
    case['artifacts']=evaluate.record_artifacts(tmp_path,'box_eval_00',[case],False)
    assert check(tmp_path,'box_eval_00',[case],False)
    assert not check(tmp_path,'box_eval_00',[case],True)


def test_evaluation_rejects_runtime_precision_different_from_full_feature_cache(tmp_path,mini_inputs,monkeypatch):
    evaluate=evaluation()
    from object_grid_jepa.student_readout import cache,train
    data,_,checkpoint=mini_inputs;cfg=small_config();root=tmp_path/'cache';run=tmp_path/'run'
    cache.prepare_cache(data,checkpoint,root,cfg,verification=True)
    train.train_decoder(root,run,cfg,verification=True)
    monkeypatch.setattr(evaluate,'extraction_signature',lambda device:{'precision':'different-from-cache'})
    with pytest.raises(ValueError,match='precision|runtime|extraction'):
        evaluate.evaluate_decoder(data,checkpoint,root,run/'best.pt',tmp_path/'new_evaluation',cfg,verification=True)


def test_corrupt_present_figures_and_meshes_are_not_treated_as_completed(tmp_path):
    evaluate=evaluation()
    (tmp_path/'meshes').mkdir();(tmp_path/'figures').mkdir()
    rows=[dict(condition=mode,status='ok') for mode in ['student_full','student_partial']]
    for row in rows:
        (tmp_path/'meshes'/f'object_eval_00_{row["condition"]}.ply').write_bytes(b'not mesh')
        (tmp_path/'figures'/f'object_eval_00_{row["condition"]}.png').write_bytes(b'')
    assert not evaluate.case_complete(tmp_path,'object_eval_00',rows,True)


def test_artifact_digest_detects_same_sized_mesh_corruption(tmp_path):
    evaluate=evaluation();record=getattr(evaluate,'record_artifacts',None)
    assert callable(record),'Per-case artifact fingerprinting is missing'
    import trimesh
    (tmp_path/'meshes').mkdir()
    path=tmp_path/'meshes'/'shape_eval_00_student_partial.ply'
    path.write_bytes(trimesh.creation.box().export(file_type='ply'))
    rows=[dict(condition='student_partial',status='ok')]
    rows[0]['artifacts']=record(tmp_path,'shape_eval_00',rows,False)
    assert evaluate.case_complete(tmp_path,'shape_eval_00',rows,False)
    raw=bytearray(path.read_bytes());raw[-1]^=1;path.write_bytes(raw)
    assert not evaluate.case_complete(tmp_path,'shape_eval_00',rows,False)
