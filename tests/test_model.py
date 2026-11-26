import numpy as np
import pytest
import torch

from object_grid_jepa.config import GridConfig,ModelConfig
from object_grid_jepa.model import GridJEPA,PointTokenizer,position_embedding,balanced_loss
from object_grid_jepa.masking import block_mask


def small_config(): return ModelConfig(grid=GridConfig(size=4),width=24,depth=1,predictor_width=24,predictor_depth=1)


def test_tokenizer_permutation_and_padding_invariance():
    tokenizer=PointTokenizer(small_config())
    points=torch.tensor([[-.02,0,0],[-.021,.001,0],[.02,.02,.02]])
    a,present=tokenizer(points)
    b,_=tokenizer(points.flip(0))
    torch.testing.assert_close(a,b)
    padded=torch.cat([points,torch.tensor([[float('nan'),0,0]])])
    c,_=tokenizer(padded,torch.tensor([True,True,True,False]))
    torch.testing.assert_close(a,c)
    assert torch.all(a[~present]==0)


def test_hidden_points_never_enter_student_pooling():
    model=GridJEPA(small_config()).eval()
    visible=torch.tensor([[.05,.05,.05],[.06,.05,.05]])
    hidden=torch.tensor([[-.07,-.07,-.07],[-.06,-.07,-.07]])
    mask=torch.zeros(64,dtype=torch.bool);mask[0]=True
    first={'full':torch.cat([visible,hidden]),'mode':'block','mask':mask}
    second={**first,'full':torch.cat([visible,hidden+.001])}
    a,ai=model.context([first]);b,bi=model.context([second])
    torch.testing.assert_close(a[0],b[0]);torch.testing.assert_close(ai[0],bi[0])


def test_all_grid_queries_work_without_full_cloud_and_positions_are_fixed():
    model=GridJEPA(small_config()).eval()
    cloud=torch.tensor([[0.,0.,0.],[.01,0.,0.]])
    out=model.infer([cloud])
    assert out.shape==(1,64,24) and torch.isfinite(out).all()
    pe=position_embedding(GridConfig(size=4),24)
    assert not torch.equal(pe[0],pe[1]) and not pe.requires_grad
    with pytest.raises(ValueError,match='observed'):
        model.infer([torch.empty(0,3)])


def test_teacher_is_stopped_and_ema_is_exact():
    model=GridJEPA(small_config())
    assert not any(p.requires_grad for p in model.teacher.parameters())
    with torch.no_grad():
        for p in model.student.parameters():p.fill_(1)
        for p in model.teacher.parameters():p.zero_()
    model.update_teacher(.9)
    for p in model.teacher.parameters():torch.testing.assert_close(p,torch.full_like(p,.1))
    model.train();assert not model.teacher.training


def test_loss_weights_examples_equally_not_target_counts():
    pred=torch.zeros(2,8,4,requires_grad=True);target=torch.randn(2,8,4)
    targets=torch.tensor([[True]*8,[True]+[False]*7])
    surface=torch.tensor([[True]*4+[False]*4,[True]*8])
    actual=balanced_loss(pred,target,targets,surface)
    expected=torch.stack([balanced_loss(pred[i:i+1],target[i:i+1],targets[i:i+1],surface[i:i+1]) for i in range(2)]).mean()
    torch.testing.assert_close(actual,expected)
    actual.backward();assert torch.isfinite(pred.grad).all()


def test_mask_sampler_hides_contiguous_regions_with_required_surface_fraction():
    grid=GridConfig(size=8);occupied=np.zeros(grid.cells,bool);occupied.reshape(8,8,8)[2:6,2:6,2:6]=True
    mask=block_mask(occupied,grid,np.random.default_rng(7))
    assert mask is not None
    fraction=occupied[mask].sum()/occupied.sum()
    assert .3<=fraction<=.7 and occupied[~mask].sum()>=4


def test_mask_sampling_does_not_exclude_tall_cans_and_bottles():
    from object_grid_jepa.config import DataConfig
    from object_grid_jepa.data import make_manifest,make_mesh
    from object_grid_jepa.geometry import sample_surface,cell_ids
    grid=GridConfig();manifest=make_manifest(DataConfig(per_family=3))
    for family in ['box','can','bottle']:
        obj=next(o for o in manifest['objects'] if o['family']==family)
        points=sample_surface(make_mesh(obj),8192,obj['sample_seed'])
        surface=np.zeros(grid.cells,bool);surface[cell_ids(points,grid)]=True
        rejected=sum(block_mask(surface,grid,np.random.default_rng(i)) is None for i in range(50))
        assert rejected<=2,(family,rejected)
