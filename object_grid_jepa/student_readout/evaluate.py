"""Same full-cloud-trained local decoder on full and partial student features."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import torch

from ..config import GridConfig,digest
from ..data import atomic_json,load_manifest
from ..geometry import sample_surface,surface_visibility,visibility_centers
from ..decoding.config import DecoderConfig
from ..decoding.evaluate import donor_maps,summarize,_view,_mesh
from ..decoding.geometry import query_lattice,solid_occupancy,field_to_mesh,overlap_metrics,surface_metrics
from ..decoding.io import atomic_array
from ..decoding.model import LocalOccupancyDecoder,decode_field
from .cache import Records
from .common import source_hash,file_sha256,load_student,student_features,extraction_signature


MODES=('student_full','student_partial')


def artifact_paths(key,rows,figure_needed):
    paths={f'meshes/{key}_{r["condition"]}.ply' for r in rows if r['condition'] in MODES and r['status']=='ok'}
    if figure_needed:paths.update(f'figures/{key}_{mode}.png' for mode in MODES)
    return paths


def record_artifacts(output,key,rows,figure_needed):
    return {name:file_sha256(Path(output)/name) for name in sorted(artifact_paths(key,rows,figure_needed))}


def case_complete(output,key,rows,figure_needed):
    if not rows:return False
    expected=artifact_paths(key,rows,figure_needed);record=rows[0].get('artifacts',{})
    if set(record)!=expected:return False
    return all((Path(output)/name).is_file() and (Path(output)/name).stat().st_size>0 and
               file_sha256(Path(output)/name)==record[name] for name in expected)


def write_report(output,report):
    atomic_json(output/'results.json',report)
    text=['# Frozen final student encoder: full-to-partial readout','',
          'One decoder trained on full-cloud student features is used for every condition. No EMA teacher features or JEPA predictor are used.',
          'Student partial uses observed XYZ only. Every fixed grid position is included: a cell without samples starts with zero point content plus position.',
          'This dense-grid diagnostic differs from the original observed-token camera context. A partial failure may reflect full-to-partial distribution shift.',
          'Full-cloud validation BCE alone selected the decoder checkpoint. Test metrics did not select it.',
          'IoU is higher-is-better; surface errors are millimetres and lower-is-better. Confidence intervals bootstrap objects.',
          'Hidden volume is strictly behind a measured depth hit; no-hit/invalid rays remain unknown. Hidden surface uses ground-truth visibility for scoring only.',
          'Empty/degenerate/full-workspace fields have workspace-diagonal surface error and zero F-score. Undefined IoU is excluded with explicit valid cases.', '',
          '| Features | Cases / failures | Full IoU | Hidden IoU | Surface error mm | Hidden completeness mm |',
          '|---|---:|---:|---:|---:|---:|']
    for name,values in report['conditions'].items():
        cells=[]
        for metric in ['full_iou','hidden_iou','surface_mean_mm','hidden_completeness_mm']:
            value=values[metric];n=value['cases']
            cell='n/a' if value['mean'] is None else f'{value["mean"]:.3f} [{value["lower"]:.3f}, {value["upper"]:.3f}]'
            cells.append(cell+f' ({n} valid cases)')
        text.append(f'| {name} | {values["cases"]} / {values["reconstruction_failures"]} | '+' | '.join(cells)+' |')
    text+=['',f'Final JEPA checkpoint step: {report["jepa_step"]}; decoder selected step: {report["decoder_step"]}.',
           f'Verification-only: {report["verification_only"]}.',
           'Both front/back images are the same reconstructed mesh rotated for display; the back view supplies no additional input.',
           'Figure object IDs were selected before assessment. Overlay: blue true feature edges, sparse translucent orange reconstructed surface samples.']
    (output/'results.md').write_text('\n'.join(text)+'\n')


def evaluate_decoder(data,checkpoint,cache,decoder_checkpoint,output,config=DecoderConfig(),verification=False):
    if not torch.cuda.is_available() and not verification:raise RuntimeError('Run pilot assessment in the Colab GPU runtime')
    if verification and (config.mesh_resolution>8 or config.surface_samples>64 or config.test_views!=1):raise ValueError('CPU verification permits8³/64 samples/1 view')
    data,cache,output=Path(data),Path(cache),Path(output);output.mkdir(parents=True,exist_ok=True)
    manifest=load_manifest(data);records=Records(cache,'test');meta=records.manifest
    if verification and len(records.objects)>3:raise ValueError('CPU verification permits3 held-out objects')
    state=torch.load(decoder_checkpoint,map_location='cpu',weights_only=False);run=state['run']
    if (run['cache_hash']!=meta['hash'] or run['cache_content_hash']!=records.content_hash or run['data_hash']!=manifest['hash'] or
        run['source_hash']!=source_hash() or run['jepa_checkpoint_sha256']!=file_sha256(checkpoint) or
        run['training_features']!='frozen_student_full_cloud' or run['predictor_used']):raise ValueError('Student decoder/cache/source mismatch')
    if run['verification_only']!=verification:raise ValueError('Cannot mix verification/pilot artifacts')
    device=torch.device('cpu' if verification else 'cuda')
    if extraction_signature(device)!=meta['extraction']:raise ValueError('Evaluation extraction runtime/precision differs from full-cloud feature cache')
    encoder,_=load_student(checkpoint,manifest['hash'],device,verification)
    grid=GridConfig(**run['grid']);trained=run['config']
    decoder=LocalOccupancyDecoder(grid,run['feature_width'],trained['hidden'],trained['depth']).to(device)
    decoder.load_state_dict(state['model']);decoder.requires_grad_(False).eval()
    available=manifest['evaluation_views']
    if config.test_views==1:views=available[:1]
    else:
        if len(available)!=24:raise ValueError('Pilot assessment requires the archived24-view schedule')
        views=available if config.test_views==24 else [available[i] for i in [0,6,12,18]]
    selected=[]
    for family in sorted({o['family'] for o in records.objects}):selected+=sorted(o['id'] for o in records.objects if o['family']==family)[:2]
    protocol=dict(config=asdict(config),source_hash=source_hash(),decoder_sha256=file_sha256(decoder_checkpoint),
                  cache_content_hash=records.content_hash,cache_hash=meta['hash'],extraction=extraction_signature(device),
                  data_hash=manifest['hash'],jepa_checkpoint_sha256=file_sha256(checkpoint),views=[v['id'] for v in views],
                  figure_objects=selected,verification_only=verification,token_policy=meta['token_policy'])
    protocol['hash']=digest(protocol)
    if (output/'protocol.json').exists() and json.loads((output/'protocol.json').read_text())!=protocol:raise ValueError('Existing student evaluation protocol differs')
    atomic_json(output/'protocol.json',protocol)
    for name in ['figures','meshes','cases']:(output/name).mkdir(exist_ok=True)
    local=cache/'partial_evaluation'/protocol['hash'];local.mkdir(parents=True,exist_ok=True)
    training=Records(cache,'train');mean=np.zeros((grid.cells,run['feature_width']),np.float64)
    for obj in training.objects:mean+=training.get(obj)[0]
    mean=(mean/len(training.objects)).astype(np.float32);wrong,same=donor_maps(records.objects,config.seed)
    queries=query_lattice(grid,config.mesh_resolution)
    def partial(object_id,view_id):
        path=local/f'{object_id}_{view_id}.npy';check=path.with_suffix('.json')
        if not (path.is_file() and check.is_file() and json.loads(check.read_text())['sha256']==file_sha256(path)):
            atomic_array(path,student_features(encoder,_view(data,object_id,view_id)['partial']))
            atomic_json(check,dict(sha256=file_sha256(path)))
        return np.load(path,allow_pickle=False)
    rows=[]
    for i,obj in enumerate(records.objects,1):
        truth_mesh=_mesh(data,obj['id']);truth_points=sample_surface(truth_mesh,config.surface_samples,config.seed)
        truth=solid_occupancy(obj,queries)
        for view in views:
            key=f'{obj["id"]}_{view["id"]}';target=output/'cases'/f'{key}.json';figure_needed=obj['id'] in selected and view==views[0]
            if target.exists():
                saved=json.loads(target.read_text())
                expected={'student_full','student_partial','mean_student'}|({'wrong_context'} if obj['id'] in wrong else set())|({'same_family_context'} if obj['id'] in same else set())
                if {r['condition'] for r in saved}==expected and case_complete(output,key,saved,figure_needed):
                    rows+=saved;print(f'[student assess] Reused {key}',flush=True);continue
            camera=_view(data,obj['id'],view['id']);depth=camera['depth'];visibility=visibility_centers(queries,depth,camera)
            hidden_truth=~surface_visibility(truth_mesh,truth_points,camera)
            features=dict(student_full=records.get(obj)[0],student_partial=partial(obj['id'],view['id']),mean_student=mean)
            if obj['id'] in wrong:features['wrong_context']=partial(wrong[obj['id']],view['id'])
            if obj['id'] in same:features['same_family_context']=partial(same[obj['id']],view['id'])
            group=[];meshes={}
            for condition,feature in features.items():
                probability=decode_field(decoder,feature,queries,config.query_chunk);mesh,status=field_to_mesh(probability,grid,config.mesh_resolution)
                full=overlap_metrics(probability>=.5,truth);hidden=overlap_metrics(probability>=.5,truth,visibility==3)
                metrics=surface_metrics(mesh,truth_mesh,truth_points,config.seed,config.surface_samples,hidden_truth,depth,camera,grid)
                group.append(dict(object_id=obj['id'],family=obj['family'],view_id=view['id'],condition=condition,status=status,
                                  full_iou=full['iou'],hidden_iou=hidden['iou'],full_union=full['union'],hidden_union=hidden['union'],
                                  hidden_volume_queries=int((visibility==3).sum()),unknown_volume_queries=int((visibility==0).sum()),**metrics))
                meshes[condition]=mesh
                if condition in MODES:
                    path=output/'meshes'/f'{key}_{condition}.ply'
                    if len(mesh.faces):
                        temporary=path.with_suffix('.tmp');temporary.write_bytes(mesh.export(file_type='ply'));temporary.replace(path)
                    elif path.exists():path.unlink()
                print(f'[student assess] {i}/{len(records.objects)} {key} {condition}: {status}; error={metrics["surface_mean_mm"]:.2f}mm',flush=True)
            if figure_needed:
                from .visualize import render_comparisons
                with np.load(data/obj['id']/'full.npz',allow_pickle=False) as z:full_cloud=z['full']
                render_comparisons(truth_mesh,full_cloud,camera['partial'],meshes['student_full'],meshes['student_partial'],camera,output/'figures',key,obj['id'])
            group[0]['artifacts']=record_artifacts(output,key,group,figure_needed)
            atomic_json(target,group);rows+=group
    with (output/'cases.jsonl').open('w') as f:
        for row in rows:f.write(json.dumps(row,allow_nan=False)+'\n')
    report=dict(verification_only=verification,test_objects=len(records.objects),views=len(views),feature_source='frozen_student',predictor_used=False,
                jepa_step=run['jepa_step'],decoder_step=state['step'],conditions=summarize(rows),protocol=protocol,
                unavailable_same_family_controls=[o['id'] for o in records.objects if o['id'] not in same])
    write_report(output,report);print('[student assess] Complete: results.md plus paired front/back figures.',flush=True)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['data','checkpoint','cache','decoder-checkpoint','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--views',type=int,choices=[4,24],default=4)
    args=p.parse_args();torch.set_num_threads(2)
    evaluate_decoder(args.data,args.checkpoint,args.cache,args.decoder_checkpoint,args.output,DecoderConfig(test_views=args.views))


if __name__=='__main__':main()
