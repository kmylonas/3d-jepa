import importlib.util
import json
import numpy as np
import pytest
import torch

from test_decoder_pipeline import mini_inputs, small_config


def module():
    assert importlib.util.find_spec('object_grid_jepa.decoding.evaluate'), 'Geometry evaluation is missing'
    from object_grid_jepa.decoding import evaluate
    return evaluate


def test_partial_inference_accepts_only_partial_xyz_and_freezes_gradients():
    evaluate = module()
    class Spy(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.weight = torch.nn.Parameter(torch.ones(1))
        def infer(self, clouds):
            assert len(clouds) == 1 and clouds[0].shape == (7, 3)
            assert not torch.is_grad_enabled()
            return torch.ones(1, 64, 6) * self.weight
    spy = Spy()
    output = evaluate.partial_features(spy, np.zeros((7, 3), np.float32))
    assert output.shape == (64, 6) and isinstance(output, np.ndarray)


def test_controls_are_deranged_and_same_family_and_failures_count():
    evaluate = module()
    objects = [dict(id=f'{family}{i}', family=family) for family in ['box', 'can'] for i in range(3)]
    wrong, same = evaluate.donor_maps(objects, 17)
    by_id = {o['id']: o for o in objects}
    assert all(k != v for k, v in wrong.items())
    assert all(k != v and by_id[k]['family'] == by_id[v]['family'] for k, v in same.items())
    rows = [dict(object_id='a', condition='predicted', reconstruction_failed=True, surface_mean_mm=277., full_iou=0.),
            dict(object_id='b', condition='predicted', reconstruction_failed=False, surface_mean_mm=1., full_iou=.8)]
    report = evaluate.summarize(rows)
    assert report['predicted']['reconstruction_failures'] == 1
    assert report['predicted']['surface_mean_mm']['mean'] == 139.
    assert report['predicted']['full_iou']['mean'] == .4


def test_tiny_end_to_end_reconstruction_and_repeated_evaluation(tmp_path, mini_inputs):
    evaluate = module()
    from object_grid_jepa.decoding.cache import prepare_cache
    from object_grid_jepa.decoding.train import train_decoder
    data, _, checkpoint = mini_inputs
    cfg = small_config(); cache = tmp_path / 'cache'; run = tmp_path / 'run'
    prepare_cache(data, checkpoint, cache, cfg, verification=True)
    train_decoder(cache, run, cfg, verification=True)
    report = evaluate.evaluate_decoder(data, checkpoint, cache, run / 'best.pt', tmp_path / 'evaluation', cfg, verification=True)
    assert report['verification_only'] and report['test_objects'] == 3
    assert report['conditions']['predicted']['cases'] == 3
    assert report['conditions']['predicted']['full_iou']['objects'] == 3
    assert len(list((tmp_path / 'evaluation' / 'figures').glob('*.png'))) == 3
    assert (tmp_path / 'evaluation' / 'results.md').is_file()
    before = (tmp_path / 'evaluation' / 'cases.jsonl').read_bytes()
    evaluate.evaluate_decoder(data, checkpoint, cache, run / 'best.pt', tmp_path / 'evaluation', cfg, verification=True)
    assert (tmp_path / 'evaluation' / 'cases.jsonl').read_bytes() == before
