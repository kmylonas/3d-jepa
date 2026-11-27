import importlib.util

import numpy as np
import pytest
import torch

from object_grid_jepa.config import DataConfig, GridConfig
from object_grid_jepa.data import make_manifest, make_mesh
from object_grid_jepa.geometry import sample_surface
from object_grid_jepa.model import point_ids


def modules():
    assert importlib.util.find_spec('object_grid_jepa.decoding') is not None, 'Local decoder package is missing'
    from object_grid_jepa.decoding import geometry, model
    return geometry, model


@pytest.mark.parametrize('family', ['box', 'can', 'bottle'])
def test_solid_labels_match_closed_polygon_mesh_not_surface_presence(family):
    geometry, _ = modules()
    record = next(o for o in make_manifest(DataConfig(per_family=3))['objects'] if o['family'] == family)
    mesh = make_mesh(record)
    rng = np.random.default_rng(23)
    queries = np.concatenate([rng.uniform(-.08, .08, (500, 3)),
                              sample_surface(mesh, 500, 17) + rng.normal(0, .001, (500, 3))])
    expected = mesh.contains(queries)
    np.testing.assert_array_equal(geometry.solid_occupancy(record, queries), expected)
    assert geometry.solid_occupancy(record, np.array([record['translation']]))[0]
    assert not geometry.solid_occupancy(record, np.array([[.079, .079, .079]]))[0]


def test_decoder_reads_only_the_queried_cells_latents_and_preserves_coordinates():
    _, model = modules()
    grid = GridConfig(size=4)
    torch.manual_seed(4)
    decoder = model.LocalOccupancyDecoder(grid, feature_width=6, hidden=16, depth=2)
    features = torch.randn(grid.cells, 6, requires_grad=True)
    queries = torch.tensor([[.001, .002, .003], [.025, .015, -.015]])
    ids = point_ids(queries, grid)
    first = decoder(features, queries)
    altered = features.detach().clone()
    other = torch.ones(grid.cells, dtype=torch.bool); other[ids] = False
    altered[other] += 1000
    torch.testing.assert_close(first, decoder(altered, queries), rtol=0, atol=0)
    first.sum().backward()
    assert features.grad[other].abs().sum() == 0
    assert features.grad[ids].abs().sum() > 0
    with pytest.raises(ValueError, match='workspace|bounds|inside'):
        decoder(features, torch.tensor([[.09, 0., 0.]]))


def test_dense_field_axis_order_and_empty_reconstruction_are_explicit():
    geometry, _ = modules()
    grid = GridConfig()
    queries = geometry.query_lattice(grid, 33)
    check = np.linalg.norm(queries - np.array([.025, -.015, .005]), axis=1) < .02
    mesh, status = geometry.field_to_mesh(check.astype(np.float32), grid, 33)
    assert status == 'ok' and len(mesh.faces) > 0
    np.testing.assert_allclose(mesh.bounds.mean(0), [.025, -.015, .005], atol=.003)
    assert mesh.volume > 0
    empty, status = geometry.field_to_mesh(np.zeros(33**3), grid, 33)
    assert status == 'empty' and len(empty.faces) == 0
    _, status = geometry.field_to_mesh(np.ones(33**3), grid, 33)
    assert status == 'full_workspace'


def test_geometry_metrics_score_identical_surfaces_and_penalize_missing_ones():
    geometry, _ = modules()
    record = make_manifest(DataConfig(per_family=3))['objects'][0]
    mesh = make_mesh(record)
    points = sample_surface(mesh, 200, 8)
    metrics = geometry.surface_metrics(mesh, mesh, points, seed=4, samples=200)
    assert metrics['surface_mean_mm'] < 1e-5 and metrics['surface_fscore_2mm'] == pytest.approx(1.)
    empty, _ = geometry.field_to_mesh(np.zeros(8**3), GridConfig(), 8)
    failed = geometry.surface_metrics(empty, mesh, points, seed=4, samples=200)
    assert failed['surface_mean_mm'] > 100 and failed['surface_fscore_2mm'] == 0
    assert failed['reconstruction_failed']


def test_vanishing_isosurface_is_degenerate_and_penalized():
    from object_grid_jepa.decoding.geometry import field_to_mesh, surface_metrics
    from object_grid_jepa.config import GridConfig
    import trimesh
    field=np.zeros((8,8,8),np.float32)
    field[5,5,5]=np.nextafter(np.float32(.5),np.float32(1.))
    mesh,status=field_to_mesh(field,GridConfig(),8)
    assert status=='degenerate' and len(mesh.faces)==0
    truth=trimesh.creation.box(extents=[.04]*3)
    metrics=surface_metrics(mesh,truth,truth.vertices)
    assert metrics['reconstruction_failed'] and metrics['surface_fscore_2mm']==0
