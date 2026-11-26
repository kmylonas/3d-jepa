import copy
import numpy as np
import pytest
import torch

from object_grid_jepa.config import GridConfig,ModelConfig
from object_grid_jepa.model import GridJEPA
from object_grid_jepa.train import optimizer_step,save_checkpoint,load_checkpoint,seed_all,validation_score,reconcile_history
from object_grid_jepa.evaluate import object_mean,object_bootstrap,donor_map,canonical_dimensions,required_views,latent_metrics,representation_stats
from object_grid_jepa.runtime import hardware_report,autocast_context


def tiny():return ModelConfig(grid=GridConfig(size=4),width=24,depth=1,predictor_width=24,predictor_depth=1)


def examples():
    rng=np.random.default_rng(7)
    return [dict(mode='camera',full=torch.tensor(rng.uniform(-.06,.06,(12,3)),dtype=torch.float32),
                 partial=torch.tensor(rng.uniform(-.03,.03,(6,3)),dtype=torch.float32)) for _ in range(3)]


def test_accumulation_matches_full_batch_and_updates_ema_once():
    seed_all(3);a=GridJEPA(tiny());b=copy.deepcopy(a)
    oa=torch.optim.AdamW([p for p in a.parameters() if p.requires_grad],lr=.0003)
    ob=torch.optim.AdamW([p for p in b.parameters() if p.requires_grad],lr=.0003)
    data=examples();before=[p.clone() for p in a.teacher.parameters()]
    optimizer_step(a,oa,data,microbatch=3,momentum=.9)
    optimizer_step(b,ob,data,microbatch=1,momentum=.9)
    for x,y in zip(a.parameters(),b.parameters()):torch.testing.assert_close(x,y,atol=1e-6,rtol=1e-5)
    for old,online,teacher in zip(before,a.student.parameters(),a.teacher.parameters()):
        torch.testing.assert_close(teacher,.9*old+.1*online)


def test_resume_restores_next_step_rng_and_rejects_changed_data(tmp_path):
    seed_all(5);model=GridJEPA(tiny());optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad])
    data=examples();optimizer_step(model,optimizer,data,1,.99)
    path=tmp_path/'last.pt';save_checkpoint(path,model,optimizer,None,step=1,run={'data_hash':'abc','condition':'mixed','seed':5},rng=np.random.default_rng(22))
    expected=torch.rand(5)
    optimizer_step(model,optimizer,data,1,.98)
    fresh=GridJEPA(tiny());fresh_opt=torch.optim.AdamW([p for p in fresh.parameters() if p.requires_grad])
    state=load_checkpoint(path,fresh,fresh_opt,None,{'data_hash':'abc','condition':'mixed','seed':5})
    torch.testing.assert_close(expected,torch.rand(5));assert state['step']==1
    optimizer_step(fresh,fresh_opt,data,1,.98)
    for a,b in zip(model.parameters(),fresh.parameters()):torch.testing.assert_close(a,b,rtol=0,atol=0)
    with pytest.raises(ValueError,match='configuration|dataset'):
        load_checkpoint(path,fresh,fresh_opt,None,{'data_hash':'wrong','condition':'mixed','seed':5})


def test_nonfinite_gradients_never_mutate_optimizer_even_with_disabled_scaler():
    model=GridJEPA(tiny());optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad])
    before={k:v.clone() for k,v in model.state_dict().items()}
    hook=next(model.student.parameters()).register_hook(lambda gradient:torch.full_like(gradient,float('inf')))
    result=optimizer_step(model,optimizer,examples(),1,.99,torch.amp.GradScaler('cuda',enabled=False))
    hook.remove();assert not result['updated'] and len(optimizer.state)==0
    for key,value in model.state_dict().items():torch.testing.assert_close(value,before[key])


def test_history_recovery_discards_uncheckpointed_steps_and_partial_tail(tmp_path):
    path=tmp_path/'history.jsonl'
    path.write_text('{"step":1}\n{"step":2}\n{"step":3}\n{"step":')
    reconcile_history(path,2)
    assert [__import__('json').loads(line)['step'] for line in path.read_text().splitlines()]==[1,2]
    reconcile_history(path,0);assert path.read_text()==''


def test_donor_assignment_is_a_label_independent_derangement():
    objects=[dict(id=str(i),family='box' if i%2 else 'bottle') for i in range(9)]
    a=donor_map(objects,seed=7)
    b=donor_map([dict(o,family='can') for o in reversed(objects)],seed=7)
    assert a==b and set(a)==set(a.values()) and all(k!=v for k,v in a.items())


def test_dimension_labels_do_not_change_with_yaw_and_incomplete_views_fail(tmp_path):
    cube=dict(family='box',params={'x':.04,'y':.04,'z':.04},yaw=np.pi/4)
    np.testing.assert_allclose(canonical_dimensions(cube),[40.,40.])
    (tmp_path/'box_000').mkdir()
    with pytest.raises(ValueError,match='Missing'):
        required_views(tmp_path,dict(id='box_000'),[dict(id='eval_00')])


def test_latent_cosine_and_rank_audits_detect_position_only_features():
    target=torch.tensor([[1.,0.],[0.,1.]])
    metrics=latent_metrics(target,target,np.array([1,2]),np.array([True,True]))
    assert metrics['surface']==0 and metrics['hidden_cosine']==pytest.approx(1)
    metrics=latent_metrics(-target,target,np.array([1,2]),np.array([True,True]))
    assert metrics['hidden_cosine']==pytest.approx(-1)
    position_only=target[None].repeat(3,1,1)
    assert representation_stats(position_only)['fixed_cell_variance']==0
    assert representation_stats(position_only)['effective_rank']==0


def test_validation_disqualifies_collapse_and_uses_ratios():
    assert validation_score(2,4,3,6,variance=.01,initial_variance=.01)==pytest.approx(.5)
    assert validation_score(0,4,0,6,variance=0,initial_variance=.01) is None
    assert validation_score(1,0,1,1,variance=.01,initial_variance=.01) is None


def test_object_weighted_metrics_and_cluster_bootstrap():
    values=[1.,1.,1.,3.];ids=['a','a','a','b']
    assert object_mean(values,ids)==pytest.approx(2.)
    result=object_bootstrap(values,ids,seed=1,repeats=100)
    assert result['mean']==2 and result['lower']<=2<=result['upper']


def test_cpu_runtime_report_does_not_claim_cuda():
    report=hardware_report()
    assert 'cuda' in report and 'torch' in report


@pytest.mark.parametrize('capability,native_supported,expected',[
    ((7,5),False,'fp16'),
    ((8,0),True,'bf16'),
    ((8,0),False,'fp16'),
])
def test_report_and_autocast_agree_on_native_gpu_precision(monkeypatch,capability,native_supported,expected):
    import contextlib
    monkeypatch.setattr(torch.cuda,'is_available',lambda:True)
    monkeypatch.setattr(torch.cuda,'mem_get_info',lambda:(8*2**30,16*2**30))
    monkeypatch.setattr(torch.cuda,'get_device_name',lambda:'test GPU')
    monkeypatch.setattr(torch.cuda,'get_device_capability',lambda *args:capability)
    # Newer PyTorch defaults to permitting BF16 emulation, including on a T4.
    monkeypatch.setattr(torch.cuda,'is_bf16_supported',lambda including_emulation=True:including_emulation or native_supported)
    assert hardware_report()['precision']==expected
    selected=[]
    @contextlib.contextmanager
    def autocast(device_type,*,dtype,enabled):
        selected.append((device_type,dtype,enabled));yield
    monkeypatch.setattr(torch,'autocast',autocast)
    with autocast_context('cuda'):pass
    assert selected==[('cuda',torch.bfloat16 if expected=='bf16' else torch.float16,True)]
