"""Decode fixed local features, score held-out geometry and render fixed examples."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import torch
import trimesh

from ..config import GridConfig, digest
from ..data import atomic_json, load_manifest
from ..evaluate import object_bootstrap
from ..geometry import sample_surface, surface_visibility, visibility_centers
from ..runtime import autocast_context
from .cache import FeatureRecords
from .config import DecoderConfig
from .geometry import field_to_mesh, overlap_metrics, query_lattice, solid_occupancy, surface_metrics
from .io import atomic_array, decoder_source_hash, file_sha256, load_frozen_jepa, extraction_signature
from .model import LocalOccupancyDecoder, decode_field


@torch.no_grad()
def partial_features(model, partial):
    """The deployable path accepts observed XYZ only; no teacher/mesh arguments."""
    device = next(model.parameters()).device
    with autocast_context(device):
        features = model.infer([torch.as_tensor(partial, device=device)])[0]
    # Predictor outputs were trained against layer-normalized teacher targets.
    # Do not re-normalize predictions and change their trained feature space.
    return features.float().cpu().numpy()


def donor_maps(objects, seed):
    rng = np.random.default_rng(seed)
    ids = [o['id'] for o in objects]; rng.shuffle(ids)
    wrong = {key:ids[(i+1)%len(ids)] for i,key in enumerate(ids)} if len(ids)>1 else {}
    same = {}
    for family in sorted({o['family'] for o in objects}):
        keys = [o['id'] for o in objects if o['family']==family];rng.shuffle(keys)
        if len(keys)>1:same.update({key:keys[(i+1)%len(keys)] for i,key in enumerate(keys)})
    return wrong, same


def summarize(rows):
    report = {}
    for condition in sorted({r['condition'] for r in rows}):
        group = [r for r in rows if r['condition']==condition]
        metrics = dict(cases=len(group), reconstruction_failures=sum(r['reconstruction_failed'] for r in group))
        for name in ['full_iou','hidden_iou','surface_mean_mm','surface_completeness_mm','surface_fscore_2mm',
                     'hidden_surface_mean_mm','hidden_completeness_mm','hidden_fscore_2mm']:
            valid = [r for r in group if r.get(name) is not None]
            metrics[name] = object_bootstrap([r[name] for r in valid], [r['object_id'] for r in valid])
            metrics[name]['cases'] = len(valid)
        report[condition] = metrics
    return report


def _view(data, object_id, view_id):
    with np.load(Path(data)/object_id/(view_id+'.npz'),allow_pickle=False) as z:
        return {name:z[name] for name in ['partial','depth','K','T_world_from_camera','T_camera_from_world']}


def _mesh(data, object_id):
    with np.load(Path(data)/object_id/'full.npz',allow_pickle=False) as z:
        return trimesh.Trimesh(vertices=z['vertices'],faces=z['faces'],process=False)


def _write_report(output, report):
    atomic_json(output/'results.json',report)
    text = ['# Frozen local geometry decoder', '',
            'Teacher reference uses the full cloud. All other reconstructions use the same teacher-trained decoder.',
            'Predicted features use partial XYZ only. No JEPA parameters are updated.',
            'IoU: higher is better. Surface errors: millimetres, lower is better. Intervals bootstrap geometry IDs.',
            'Hidden volume means strictly behind a measured depth hit; invalid/outside rays are unknown.',
            'Hidden surface completeness measures genuinely occluded ground-truth surface against the reconstruction.',
            'Empty/degenerate/full-workspace reconstructions incur workspace-diagonal surface error and F-score zero.',
            'IoU with empty union is undefined and counted explicitly through the reported valid-case denominator.', '',
            '| Features | Cases | Failures | Full IoU | Hidden IoU | Surface error mm | Hidden completeness mm |',
            '|---|---:|---:|---:|---:|---:|---:|']
    for name, values in report['conditions'].items():
        numbers = []
        for key in ['full_iou','hidden_iou','surface_mean_mm','hidden_completeness_mm']:
            value = values[key]
            numbers.append('n/a' if value['mean'] is None else f'{value["mean"]:.3f} [{value["lower"]:.3f}, {value["upper"]:.3f}]')
        text.append(f'| {name} | {values["cases"]} | {values["reconstruction_failures"]} | '+ ' | '.join(numbers)+' |')
    text += ['', 'Read teacher reconstruction first: poor teacher surfaces mean the readout has not established a useful geometry reference.',
             'A strong teacher reference with poor predicted geometry indicates teacher-to-predictor transfer/alignment or prediction failure.',
             'Compare predicted geometry with mean and wrong-context controls before claiming instance-specific completion.',
             'Selected figures were fixed by object IDs before reconstruction; opposing views show the hidden back.',
             f'Verification-only run: {report["verification_only"]}. Decoder step: {report["decoder_step"]}.']
    (output/'results.md').write_text('\n'.join(text)+'\n')


def evaluate_decoder(data, checkpoint, cache, decoder_checkpoint, output, config=DecoderConfig(), verification=False):
    if not torch.cuda.is_available() and not verification:raise RuntimeError('Run dense pilot evaluation in the Colab GPU runtime')
    if verification and (config.mesh_resolution>8 or config.surface_samples>64 or config.test_views!=1):
        raise ValueError('CPU verification permits resolution8,64 surface samples and1 view')
    device = torch.device('cpu' if verification else 'cuda')
    data, cache, output = Path(data),Path(cache),Path(output);output.mkdir(parents=True,exist_ok=True)
    manifest = load_manifest(data);records = FeatureRecords(cache,'test');metadata = records.manifest
    state = torch.load(decoder_checkpoint,map_location='cpu',weights_only=False);run = state['run']
    if (run['cache_hash']!=metadata['hash'] or run['cache_content_hash']!=records.content_hash or run['data_hash']!=manifest['hash'] or
        run['jepa_checkpoint_sha256']!=file_sha256(checkpoint) or run['source_hash']!=decoder_source_hash()):
        raise ValueError('Decoder/cache/source/checkpoint mismatch; evaluation refused')
    if run['verification_only']!=verification:raise ValueError('Verification and pilot artifacts cannot be mixed')
    jepa, source = load_frozen_jepa(checkpoint,manifest['hash'],device,verification)
    grid = GridConfig(**run['grid']);trained = run['config']
    decoder = LocalOccupancyDecoder(grid,run['feature_width'],trained['hidden'],trained['depth']).to(device)
    decoder.load_state_dict(state['model']);decoder.requires_grad_(False).eval()
    available = manifest['evaluation_views']
    if config.test_views==1:views=available[:1]
    elif config.test_views==4:
        if len(available)!=24:raise ValueError('Primary four-view protocol requires the archived24-view schedule')
        views=[available[i] for i in [0,6,12,18]]
    else:
        if len(available)!=24:raise ValueError('Full protocol requires24 views')
        views=available
    if verification and len(records.objects)>3:raise ValueError('CPU verification permits at most3 test objects')
    selected=[]
    for family in sorted({o['family'] for o in records.objects}):
        selected += sorted([o['id'] for o in records.objects if o['family']==family])[:2]
    protocol = dict(config=asdict(config),decoder_sha256=file_sha256(decoder_checkpoint),jepa_sha256=source['checkpoint_sha256'],
                    data_hash=manifest['hash'],cache_content_hash=records.content_hash,extraction=extraction_signature(device),
                    source_hash=decoder_source_hash(),verification_only=verification,
                    views=[v['id'] for v in views],figure_objects=selected,decoder_step=state['step'])
    protocol['hash']=digest(protocol)
    if (output/'protocol.json').exists() and json.loads((output/'protocol.json').read_text())!=protocol:
        raise ValueError('Existing evaluation protocol differs; choose a fresh output directory')
    atomic_json(output/'protocol.json',protocol)
    local = cache/'evaluation'/protocol['hash'];local.mkdir(parents=True,exist_ok=True)
    for folder in ['cases','figures','meshes']:(output/folder).mkdir(exist_ok=True)
    training=FeatureRecords(cache,'train');mean=np.zeros((grid.cells,run['feature_width']),np.float64)
    for obj in training.objects:mean+=training.get(obj)[0]
    mean=(mean/len(training.objects)).astype(np.float32)
    wrong, same = donor_maps(records.objects,config.seed)
    queries=query_lattice(grid,config.mesh_resolution)
    def predict(object_id,view_id):
        target=local/f'{object_id}_{view_id}_features.npy'
        if not target.exists():atomic_array(target,partial_features(jepa,_view(data,object_id,view_id)['partial']))
        return np.load(target,allow_pickle=False)
    rows=[]
    for number,obj in enumerate(records.objects,1):
        truth_mesh=_mesh(data,obj['id']);truth_points=sample_surface(truth_mesh,config.surface_samples,config.seed)
        truth=solid_occupancy(obj,queries)
        for view in views:
            key=f'{obj["id"]}_{view["id"]}';case_path=output/'cases'/(key+'.json')
            figure_needed=obj['id'] in selected and view==views[0]
            if case_path.exists() and (not figure_needed or (output/'figures'/(key+'.png')).exists()):
                rows.extend(json.loads(case_path.read_text()));print(f'[decode] Reused {key}',flush=True);continue
            camera=_view(data,obj['id'],view['id']);depth=camera['depth']
            visibility=visibility_centers(queries,depth,camera);hidden=visibility==3
            hidden_truth=~surface_visibility(truth_mesh,truth_points,camera)
            features=dict(teacher=records.get(obj)[0],predicted=predict(obj['id'],view['id']),mean=mean)
            if obj['id'] in wrong:features['wrong_context']=predict(wrong[obj['id']],view['id'])
            if obj['id'] in same:features['same_family_context']=predict(same[obj['id']],view['id'])
            meshes={};case_rows=[]
            for condition,f in features.items():
                probability=decode_field(decoder,f,queries,config.query_chunk)
                mesh,status=field_to_mesh(probability,grid,config.mesh_resolution)
                full=overlap_metrics(probability>=.5,truth);occluded=overlap_metrics(probability>=.5,truth,hidden)
                metrics=surface_metrics(mesh,truth_mesh,truth_points,config.seed,config.surface_samples,
                                        hidden_truth,depth,camera,grid)
                row=dict(object_id=obj['id'],family=obj['family'],view_id=view['id'],condition=condition,
                         status=status,full_iou=full['iou'],hidden_iou=occluded['iou'],hidden_volume_queries=int(hidden.sum()),
                         unknown_volume_queries=int((visibility==0).sum()),full_union=full['union'],hidden_union=occluded['union'],**metrics)
                case_rows.append(row);meshes[condition]=mesh
                if condition=='predicted' or (figure_needed and condition=='teacher'):
                    if len(mesh.faces):mesh.export(output/'meshes'/f'{key}_{condition}.ply')
                print(f'[decode] {number}/{len(records.objects)} {key} {condition}: {status}; surface={metrics["surface_mean_mm"]:.2f}mm',flush=True)
            if figure_needed:
                from .visualize import render_comparison
                render_comparison(truth_mesh,camera['partial'],meshes['teacher'],meshes['predicted'],camera,
                                  output/'figures'/(key+'.png'),grid,obj['id'])
            atomic_json(case_path,case_rows);rows.extend(case_rows)
    with (output/'cases.jsonl').open('w') as stream:
        for row in rows:stream.write(json.dumps(row,allow_nan=False)+'\n')
    report=dict(verification_only=verification,test_objects=len(records.objects),views=len(views),
                decoder_step=state['step'],conditions=summarize(rows),protocol=protocol,
                unavailable_same_family_controls=[o['id'] for o in records.objects if o['id'] not in same])
    _write_report(output,report)
    print('[decode] Finished. Read results.md and the fixed comparison figures.',flush=True)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['data','checkpoint','cache','decoder-checkpoint','output']:p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--views',type=int,choices=[4,24],default=4);p.add_argument('--verify-cpu',action='store_true')
    args=p.parse_args();torch.set_num_threads(2)
    cfg=DecoderConfig(test_views=args.views)
    if args.verify_cpu:cfg=DecoderConfig(mesh_resolution=8,test_views=1,surface_samples=64,query_chunk=64)
    evaluate_decoder(args.data,args.checkpoint,args.cache,args.decoder_checkpoint,args.output,cfg,args.verify_cpu)


if __name__=='__main__':main()
