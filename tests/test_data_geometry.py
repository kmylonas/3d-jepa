import numpy as np
import pytest

from object_grid_jepa.config import GridConfig, DataConfig
from object_grid_jepa.geometry import grid_centers, cell_ids, camera, backproject, render_depth, visibility_centers, visibility_groups, sample_surface
from object_grid_jepa.data import make_manifest, make_mesh, generate_dataset, load_example
from object_grid_jepa import data as data_module


def test_fixed_grid_boundaries_and_unknown_depth():
    grid=GridConfig()
    assert grid_centers(grid).shape==(4096,3)
    ids=cell_ids(np.array([[-.08,-.08,-.08],[.08,.08,.08],[.081,0,0]]),grid)
    np.testing.assert_array_equal(ids,[0,4095,-1])
    cam=camera(0,25,size=16)
    labels=visibility_centers(grid_centers(grid),np.full((16,16),np.nan),cam)
    assert np.all(labels==0)  # unknown, never empty/free


def test_watertight_metric_objects_and_no_duplicate_or_split_leakage():
    cfg=DataConfig(per_family=10)
    a=make_manifest(cfg);b=make_manifest(cfg)
    assert a==b and len(a['objects'])==30
    assert len({r['geometry_hash'] for r in a['objects']})==30
    assert {s:sum(r['split']==s for r in a['objects']) for s in ['train','val','test']}=={'train':21,'val':3,'test':6}
    for obj in a['objects']:
        mesh=make_mesh(obj)
        assert mesh.is_watertight and mesh.volume>0
        assert np.all(mesh.bounds>=-.08) and np.all(mesh.bounds<=.08)
        xyz=sample_surface(mesh,512,seed=7)
        np.testing.assert_array_equal(xyz,sample_surface(mesh,512,seed=7))


def test_first_hit_depth_and_backprojection():
    obj=make_manifest(DataConfig(per_family=3))['objects'][0]
    obj=dict(obj,params={'x':.04,'y':.04,'z':.04},yaw=0.,translation=[0.,0.,0.])
    mesh=make_mesh(obj);cam=camera(0,0,size=33)
    depth=render_depth(mesh,cam)
    assert depth[16,16]==pytest.approx(.33,abs=1e-6)
    xyz=backproject(depth,cam)
    assert len(xyz)>0 and np.isfinite(xyz).all()
    cube_surface=np.max(np.abs(xyz),axis=1)
    np.testing.assert_allclose(cube_surface,.02,atol=1e-6)
    assert xyz[:,0].min()>.01999  # no back-face points in this frontal camera


def test_surface_visibility_groups_are_disjoint_including_mixed_cells():
    ids=np.array([1,1,2,2,3,3]);visible=np.array([True,False,True,True,False,False])
    groups=visibility_groups(ids,visible,8)
    assert groups[1]==3 and groups[2]==1 and groups[3]==2
    assert groups[0]==0 and len(groups)==8


def test_minimal_debug_manifest_keeps_all_three_splits():
    manifest=make_manifest(DataConfig(per_family=3))
    assert {s:sum(r['split']==s for r in manifest['objects']) for s in ['train','val','test']}=={'train':3,'val':3,'test':3}


def test_dataset_cache_roundtrip_and_refuses_different_manifest(tmp_path):
    cfg=DataConfig(per_family=3,full_points=128,partial_points=64,image_size=16)
    m=make_manifest(cfg)
    generate_dataset(tmp_path,m,limit=1,views=1)
    audit=__import__('json').loads((tmp_path/'dataset_audit.json').read_text())
    assert audit['cached_objects']==1 and audit['cached_views']==1 and not audit['complete']
    view='train_00' if m['objects'][0]['split']=='train' else 'eval_00'
    item=load_example(tmp_path,m['objects'][0]['id'],view)
    assert item['full'].shape==(128,3) and 0<len(item['partial'])<=64
    assert item['geometry_hash']==m['objects'][0]['geometry_hash']
    with pytest.raises(ValueError,match='manifest'):
        generate_dataset(tmp_path,make_manifest(DataConfig(per_family=3,seed=99)),limit=1,views=1)


def test_generation_reports_before_rendering_and_resumes_cached_views(tmp_path,monkeypatch,capsys):
    import json
    manifest=make_manifest(DataConfig(per_family=3,full_points=128,partial_points=64,image_size=16))
    original=data_module.render_depth
    def render(mesh,cam):
        assert manifest['objects'][0]['id'] in capsys.readouterr().out
        progress=json.loads((tmp_path/'generation_progress.json').read_text())
        assert progress['completed_views']==0 and progress['total_views']==1
        assert progress['current_view'] is not None
        return original(mesh,cam)
    monkeypatch.setattr(data_module,'render_depth',render)
    generate_dataset(tmp_path,manifest,limit=1,views=1)
    progress=json.loads((tmp_path/'generation_progress.json').read_text())
    assert progress['phase']=='finished' and progress['completed_views']==1 and progress['generated_views']==1
    files={p:p.read_bytes() for p in tmp_path.glob('*/*.npz')}
    def unexpected_render(*args):raise AssertionError('Cached views must not be rendered again')
    monkeypatch.setattr(data_module,'render_depth',unexpected_render)
    generate_dataset(tmp_path,manifest,limit=1,views=1)
    progress=json.loads((tmp_path/'generation_progress.json').read_text())
    assert progress['cached_views']==1 and progress['generated_views']==0 and progress['completed_views']==1
    assert all(p.read_bytes()==content for p,content in files.items())
