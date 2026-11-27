"""Exact labels for the pilot solids, dense queries and geometric assessment."""
import numpy as np
import trimesh
import warnings

from ..config import GridConfig
from ..geometry import sample_surface, visibility_centers


def solid_occupancy(record, xyz):
    """Enclosed solid volume, including the generator's exact64-gon radial shape."""
    xyz = np.asarray(xyz, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
        raise ValueError('Expected finite query XYZ coordinates')
    c, s = np.cos(record['yaw']), np.sin(record['yaw'])
    rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])
    local = (xyz - record['translation']) @ rotation
    p = record['params']
    if record['family'] == 'box':
        return (np.abs(local) <= np.array([p['x'], p['y'], p['z']]) / 2).all(-1)
    if record['family'] not in ['can', 'bottle']:
        raise ValueError('Analytic labels support only the verified procedural pilot solids')
    h, r = p['height'], p['diameter'] / 2
    radius = np.full(len(local), r)
    if record['family'] == 'bottle':
        start, end = h * (p['shoulder'] - .5), h * .35
        fraction = np.clip((local[:, 2] - start) / (end - start), 0, 1)
        radius *= 1 - fraction * (1 - p['neck_ratio'])
    angle = np.arctan2(local[:, 1], local[:, 0])
    step = 2 * np.pi / 64
    normal_angle = (np.floor(angle / step) + .5) * step
    radial_limit = radius * np.cos(np.pi / 64) / np.cos(angle - normal_angle)
    return (np.abs(local[:, 2]) <= h / 2) & (np.linalg.norm(local[:, :2], axis=1) <= radial_limit)


def query_lattice(grid, resolution):
    if resolution < 4:
        raise ValueError('Need at least4 samples per query axis')
    axis = np.linspace(grid.lower, grid.upper, resolution, dtype=np.float32)
    return np.stack(np.meshgrid(axis, axis, axis, indexing='ij'), -1).reshape(-1, 3)


def empty_mesh():
    return trimesh.Trimesh(vertices=np.empty((0, 3)), faces=np.empty((0, 3), dtype=np.int64), process=False)


def field_to_mesh(probability, grid, resolution):
    field = np.asarray(probability, dtype=np.float32).reshape((resolution,) * 3)
    if not np.isfinite(field).all() or field.min() < 0 or field.max() > 1:
        raise ValueError('Occupancy field must contain finite probabilities')
    if field.max() < .5:
        return empty_mesh(), 'empty'
    if field.min() >= .5:
        return empty_mesh(), 'full_workspace'
    from skimage.measure import marching_cubes
    spacing = (grid.upper - grid.lower) / (resolution - 1)
    try:
        with warnings.catch_warnings():
            # skimage0.26's internal shape assignment is deprecated in NumPy2.5.
            warnings.filterwarnings('ignore', message='Setting the shape on a NumPy array.*',
                                    category=DeprecationWarning, module=r'skimage\.measure\._marching_cubes.*')
            vertices, faces, _, _ = marching_cubes(field, level=.5, spacing=(spacing,) * 3)
    except (ValueError, RuntimeError):
        return empty_mesh(), 'degenerate'
    mesh = trimesh.Trimesh(vertices=vertices + grid.lower, faces=faces, process=False)
    if not len(mesh.faces) or not np.isfinite(mesh.area) or mesh.area<=0:
        return empty_mesh(), 'degenerate'
    if mesh.volume < 0:
        mesh.invert()
    return mesh, 'ok'


def overlap_metrics(predicted, truth, region=None):
    predicted, truth = np.asarray(predicted, bool), np.asarray(truth, bool)
    region = np.ones(len(truth), bool) if region is None else np.asarray(region, bool)
    union = int(((predicted | truth) & region).sum())
    intersection = int(((predicted & truth) & region).sum())
    return dict(iou=intersection / union if union else None, union=union,
                intersection=intersection, query_count=int(region.sum()))


def mesh_distances(mesh, points, chunk=512):
    if not len(mesh.faces):
        raise ValueError('Cannot measure distance to an empty mesh')
    return np.concatenate([trimesh.proximity.closest_point(mesh, points[i:i + chunk])[1]
                           for i in range(0, len(points), chunk)])


def _fscore(precision, recall):
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.


def surface_metrics(predicted, truth_mesh, truth_points, seed=17, samples=2048,
                    hidden_truth=None, depth=None, cam=None, grid=GridConfig()):
    """Empty reconstructions incur workspace-diagonal error, never disappear."""
    penalty = (grid.upper - grid.lower) * np.sqrt(3) * 1000
    failed = not len(predicted.faces)
    if failed:
        result = dict(surface_mean_mm=float(penalty), surface_completeness_mm=float(penalty),
                      surface_fscore_2mm=0., reconstruction_failed=True)
        if hidden_truth is not None and np.any(hidden_truth):
            result.update(hidden_surface_mean_mm=float(penalty), hidden_completeness_mm=float(penalty),
                          hidden_fscore_2mm=0., hidden_truth_points=int(np.sum(hidden_truth)), hidden_predicted_points=0)
        return result
    predicted_points = sample_surface(predicted, samples, seed)
    to_truth = mesh_distances(truth_mesh, predicted_points)
    to_prediction = mesh_distances(predicted, truth_points)
    precision, recall = float(np.mean(to_truth <= .002)), float(np.mean(to_prediction <= .002))
    result = dict(surface_mean_mm=float(.5 * (to_truth.mean() + to_prediction.mean()) * 1000),
                  surface_completeness_mm=float(to_prediction.mean() * 1000),
                  surface_fscore_2mm=_fscore(precision, recall), reconstruction_failed=False)
    if hidden_truth is not None and np.any(hidden_truth):
        hidden_truth = np.asarray(hidden_truth, bool)
        hidden_predicted = visibility_centers(predicted_points, depth, cam) == 3
        hidden_recall = float(np.mean(to_prediction[hidden_truth] <= .002))
        hidden_precision = float(np.mean(to_truth[hidden_predicted] <= .002)) if hidden_predicted.any() else 0.
        precision_error = float(to_truth[hidden_predicted].mean() * 1000) if hidden_predicted.any() else penalty
        completeness = float(to_prediction[hidden_truth].mean() * 1000)
        result.update(hidden_surface_mean_mm=.5 * (precision_error + completeness),
                      hidden_completeness_mm=completeness, hidden_fscore_2mm=_fscore(hidden_precision, hidden_recall),
                      hidden_truth_points=int(hidden_truth.sum()), hidden_predicted_points=int(hidden_predicted.sum()))
    return result
