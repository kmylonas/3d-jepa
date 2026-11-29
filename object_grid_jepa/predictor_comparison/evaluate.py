"""Paired geometry assessment of frozen encoder and predictor pathways."""
import argparse
from dataclasses import asdict
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from ..config import GridConfig,digest
from ..data import atomic_json,load_manifest
from ..evaluate import object_bootstrap
from ..geometry import sample_surface,surface_visibility,visibility_centers
from ..decoding.config import DecoderConfig
from ..decoding.evaluate import summarize,_view,_mesh
from ..decoding.geometry import query_lattice,solid_occupancy,field_to_mesh,overlap_metrics,surface_metrics
from ..decoding.io import atomic_array
from ..decoding.model import LocalOccupancyDecoder,decode_field
from .common import ARMS,source_hash,file_sha256,load_pathways,features_for,extraction_signature
from .cache import Records

MODES=('full','partial')
METRICS=('full_iou','hidden_iou','surface_mean_mm','hidden_completeness_mm','surface_fscore_2mm','hidden_fscore_2mm')


CONTRASTS=(('jepa','random'),('predictor','jepa'),('predictor','random'))
TRAINING_FIELDS=('hidden','depth','steps','objects_per_step','queries_per_object',
                 'cache_queries','validate_every','learning_rate','seed')


def assessment_signature():
    # Geometry and renderer versions can change on a Colab reset independently
    # of Torch/NumPy. They must participate in saved-case protocol identity.
    return {name:version(name) for name in ('scikit-image','trimesh','rtree','scipy','matplotlib','pillow')}



def paired_gains(rows):
    pairs={}
    for row in rows:
        if row['arm'] not in ARMS or row['input_mode'] not in MODES:raise ValueError('Unknown paired arm/input mode')
        key=(row['input_mode'],row['object_id'],row['view_id']);pair=pairs.setdefault(key,{})
        if row['arm'] in pair:raise ValueError('Duplicate paired object/view/arm')
        pair[row['arm']]=row
    if any(set(pair)!=set(ARMS) for pair in pairs.values()):raise ValueError('Missing matched pair for object/view/input')
    result={}
    for candidate,baseline in CONTRASTS:
        contrast=result[f'{candidate}_vs_{baseline}']={}
        for mode in sorted({key[0] for key in pairs}):
            selected=[(key,pair) for key,pair in pairs.items() if key[0]==mode];contrast[mode]={}
            for metric in METRICS:
                values=[];ids=[]
                for key,pair in selected:
                    a,b=pair[candidate].get(metric),pair[baseline].get(metric)
                    if a is None or b is None:continue
                    values.append(b-a if metric.endswith('_mm') else a-b);ids.append(key[1])
                contrast[mode][metric]=dict(**object_bootstrap(values,ids),paired_cases=len(values),undefined_pairs=len(selected)-len(values),
                    direction=f'{baseline}_minus_{candidate}' if metric.endswith('_mm') else f'{candidate}_minus_{baseline}')
    return result


def artifacts(output,key,rows,figure_needed):
    names={f'meshes/{key}_{r["arm"]}_{r["input_mode"]}.ply' for r in rows if r['status']=='ok'}
    if figure_needed:names.update(f'figures/{key}_{mode}.png' for mode in MODES)
    return {name:file_sha256(Path(output)/name) for name in sorted(names)}


def complete(output,key,rows,figure_needed):
    expected={f'meshes/{key}_{r["arm"]}_{r["input_mode"]}.ply' for r in rows if r['status']=='ok'}
    if figure_needed:expected.update(f'figures/{key}_{mode}.png' for mode in MODES)
    saved=rows[0].get('artifacts',{}) if rows else {}
    return set(saved)==expected and all((Path(output)/n).is_file() and (Path(output)/n).stat().st_size>0 and file_sha256(Path(output)/n)==saved[n] for n in expected)



def read_case(path,protocol_hash):
    try:
        payload=json.loads(Path(path).read_text())
        if (not isinstance(payload,dict) or payload.get('protocol_hash')!=protocol_hash or
            not isinstance(payload.get('rows'),list) or not all(isinstance(r,dict) for r in payload['rows']) or
            payload.get('rows_hash')!=digest(payload['rows'])):return []
        return payload['rows']
    except (OSError,ValueError):return []


def write_report(output,report):
    atomic_json(output/'results.json',report)
    text=['# Matched frozen encoder and predictor pathways','',
          'All three decoders are trained separately on their own full-cloud features. All JEPA parameters remain frozen.',
          'Heads share architecture, initialization, training object/query sequence, labels, update budget and full-cloud validation selection rule.',
          'Encoder-only paths include all grid cells, with zero point content plus position at no-sample cells.',
          'Predictor path uses the original JEPA inference: observed surface-cell encoder context, then predictions at all grid locations.',
          'This is a pathway comparison; context token policy differs, so it does not isolate predictor depth alone.',
          'Encoder features use layer normalization; predictor outputs stay raw, as in JEPA training. No teacher features are used.',
          'Hidden regions are relative to the reference camera, including for full inputs. Missing surfaces incur explicit distance penalties and zero F-score.',
          'IoU/F-score are higher-is-better; errors are millimetres and lower-is-better. Intervals bootstrap matched objects after averaging their views.',
          'One encoder/head seed only; intervals do not measure training-seed variability.','',
          '| Pathway | Input | Cases / failures | Full IoU | Hidden IoU | Surface error mm | Hidden completeness mm | Full F-score | Hidden F-score |',
          '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for arm in ARMS:
        for mode,values in report['arms'][arm].items():
            numbers=[]
            for metric in METRICS:
                v=values[metric];numbers.append(('n/a' if v['mean'] is None else f'{v["mean"]:.3f}')+f' ({v["cases"]} valid)')
            text.append(f'| {arm} | {mode} | {values["cases"]} / {values["reconstruction_failures"]} | '+' | '.join(numbers)+' |')
    text+=['','## Paired gains — positive favors the first named pathway','',
           '| Contrast | Input | Metric | Mean gain [95% interval] | Valid pairs / undefined pairs | Objects |',
           '|---|---|---|---:|---:|---:|']
    for contrast,modes in report['gains'].items():
        for mode,metrics in modes.items():
            for metric,v in metrics.items():
                number='n/a' if v['mean'] is None else f'{v["mean"]:.3f} [{v["lower"]:.3f}, {v["upper"]:.3f}]'
                text.append(f'| {contrast} | {mode} | {metric} | {number} | {v["paired_cases"]} / {v["undefined_pairs"]} | {v["objects"]} |')
    text+=['',f'Random encoder seed: {report["encoder_seed"]}. Selected decoder updates: {report["selected_steps"]}.',
           'Compare full-cloud geometry retention and camera-hidden completion separately. Full-to-partial decoder transfer is part of the partial test.',
           'Geometry labels supervise every decoder head. This evaluates frozen self-supervised representations with supervised readouts.',
           f'Verification-only: {report["verification_only"]}.']
    (output/'results.md').write_text('\n'.join(text)+'\n')


def evaluate_comparison(data,checkpoint,cache,runs,output,config=DecoderConfig(),verification=False):
    if not torch.cuda.is_available() and not verification:raise RuntimeError('Run comparison assessment in the Colab GPU runtime')
    if verification and (config.mesh_resolution>8 or config.surface_samples>64 or config.test_views!=1):raise ValueError('CPU verification requires8³/64 samples/1 view')
    data,cache,runs,output=map(Path,[data,cache,runs,output]);manifest=load_manifest(data);records={a:Records(cache,a,'test') for a in ARMS}
    meta=records['jepa'].manifest
    if verification and len(records['jepa'].objects)>3:raise ValueError('CPU verification permits3 held-out objects')
    if meta['verification_only']!=verification or meta['data_hash']!=manifest['hash'] or meta['checkpoint_sha256']!=file_sha256(checkpoint):raise ValueError('Comparison cache/data/checkpoint mismatch')
    device=torch.device('cpu' if verification else 'cuda');runtime=extraction_signature(device)
    if runtime!=meta['extraction']:raise ValueError('Assessment extraction runtime/precision differs from feature cache')
    decoders={};states={}
    for arm in ARMS:
        state=torch.load(runs/arm/'best.pt',map_location='cpu',weights_only=False);run=state['run']
        last=torch.load(runs/arm/'last.pt',map_location='cpu',weights_only=False)
        if any(run['config'].get(k)!=getattr(config,k) for k in TRAINING_FIELDS):
            raise ValueError('Decoder training protocol differs from requested training budget/configuration')
        if last['run']!=run or last['step']!=run['config']['steps'] or not 0<state['step']<=last['step']:raise ValueError('All matched decoder runs must be complete')
        try:selection=json.loads((runs/arm/'selection.json').read_text())
        except (OSError,ValueError):raise ValueError('Missing/invalid decoder validation-selection record') from None
        selected_bce=state.get('last_entry',{}).get('validation',{}).get('bce')
        if (not isinstance(selected_bce,(int,float)) or not np.isfinite(selected_bce) or
            selected_bce!=state['best'] or selected_bce!=last['best'] or selection.get('validation_bce')!=selected_bce or
            selection.get('step')!=state['step'] or selection.get('run_hash')!=digest(run) or
            selection.get('checkpoint_sha256')!=file_sha256(runs/arm/'best.pt')):
            raise ValueError('Decoder validation-selection checkpoint identity/minimum differs')
        expected=dict(arm=arm,encoder_pretrained=arm!='random',encoder_finetuned=False,predictor_used=arm=='predictor',pathway_hash=meta['pathway_hashes'][arm],token_policy=meta['token_policies'][arm],
                      feature_normalization=meta['feature_normalization'][arm],
                      reference_checkpoint_sha256=meta['checkpoint_sha256'],data_hash=meta['data_hash'],source_hash=source_hash(),
                      cache_hash=meta['hash'],cache_content_hash=records[arm].content_hash,supervision_hash=records[arm].supervision_hash,
                      decoder_runtime=runtime,verification_only=verification,training_input='full_cloud',grid=meta['grid'],feature_width=meta['feature_width'])
        if any(run.get(k)!=v for k,v in expected.items()):raise ValueError('Matched decoder/cache/source configuration mismatch')
        if arm!='jepa' and any(run[k]!=states['jepa']['run'][k] for k in ['config','initial_decoder_hash','batch_seed','encoder_seed','supervision_hash']):
            raise ValueError('Heads do not share the matched initialization/configuration/schedule')
        model=LocalOccupancyDecoder(GridConfig(**run['grid']),run['feature_width'],run['config']['hidden'],run['config']['depth']).to(device)
        model.load_state_dict(state['model']);decoders[arm]=model.requires_grad_(False).eval();states[arm]=state
    encoders,loaded=load_pathways(checkpoint,manifest['hash'],device,verification)
    if loaded['pathway_hashes']!=meta['pathway_hashes']:raise ValueError('Frozen encoder fingerprint differs from cache')
    available=manifest['evaluation_views']
    if config.test_views==1:views=available[:1]
    else:
        if len(available)!=24:raise ValueError('Pilot comparison requires24 archived evaluation views')
        views=available if config.test_views==24 else [available[i] for i in [0,6,12,18]]
    objects=records['jepa'].objects;selected=[]
    for family in sorted({o['family'] for o in objects}):selected+=sorted(o['id'] for o in objects if o['family']==family)[:2]
    protocol=dict(config=asdict(config),source_hash=source_hash(),cache_hash=meta['hash'],cache_content_hash=records['jepa'].content_hash,
                  decoder_files={a:file_sha256(runs/a/'best.pt') for a in ARMS},data_hash=manifest['hash'],extraction=runtime,
                  assessment_runtime=assessment_signature(),
                  pathway_hashes=meta['pathway_hashes'],token_policies=meta['token_policies'],
                  feature_normalization=meta['feature_normalization'],views=[v['id'] for v in views],figure_objects=selected,verification_only=verification)
    protocol['hash']=digest(protocol);output.mkdir(parents=True,exist_ok=True)
    if (output/'protocol.json').exists() and json.loads((output/'protocol.json').read_text())!=protocol:raise ValueError('Existing comparison protocol differs')
    atomic_json(output/'protocol.json',protocol)
    for name in ['cases','figures','meshes']:(output/name).mkdir(exist_ok=True)
    local=cache/'partial_features'/protocol['hash'];local.mkdir(parents=True,exist_ok=True)
    def partial(arm,obj,view):
        path=local/f'{obj}_{view}_{arm}.npy';marker=path.with_suffix('.json')
        if not (path.is_file() and marker.is_file() and json.loads(marker.read_text())['sha256']==file_sha256(path)):
            atomic_array(path,features_for(arm,encoders[arm],_view(data,obj,view)['partial']));atomic_json(marker,dict(sha256=file_sha256(path)))
        return np.load(path,allow_pickle=False)
    grid=decoders['jepa'].grid;queries=query_lattice(grid,config.mesh_resolution);rows=[]
    for i,obj in enumerate(objects,1):
        truth_mesh=_mesh(data,obj['id']);truth_points=sample_surface(truth_mesh,config.surface_samples,config.seed);truth=solid_occupancy(obj,queries)
        for view in views:
            key=f'{obj["id"]}_{view["id"]}';target=output/'cases'/f'{key}.json';figure_needed=obj['id'] in selected and view==views[0]
            if target.exists():
                saved=read_case(target,protocol['hash'])
                if (len(saved)==len(ARMS)*len(MODES) and {(r['arm'],r['input_mode']) for r in saved}=={(a,m) for a in ARMS for m in MODES} and
                    all(r['object_id']==obj['id'] and r['view_id']==view['id'] for r in saved) and complete(output,key,saved,figure_needed)):
                    rows+=saved;print(f'[comparison assess] Reused {key}',flush=True);continue
            camera=_view(data,obj['id'],view['id']);depth=camera['depth'];visibility=visibility_centers(queries,depth,camera)
            hidden_truth=~surface_visibility(truth_mesh,truth_points,camera);meshes={m:{} for m in MODES};group=[]
            for arm in ARMS:
                for mode in MODES:
                    feature=records[arm].get(obj)[0] if mode=='full' else partial(arm,obj['id'],view['id'])
                    probability=decode_field(decoders[arm],feature,queries,config.query_chunk);mesh,status=field_to_mesh(probability,grid,config.mesh_resolution)
                    metrics=surface_metrics(mesh,truth_mesh,truth_points,config.seed,config.surface_samples,hidden_truth,depth,camera,grid)
                    full=overlap_metrics(probability>=.5,truth);hidden=overlap_metrics(probability>=.5,truth,visibility==3)
                    group.append(dict(object_id=obj['id'],view_id=view['id'],family=obj['family'],arm=arm,input_mode=mode,
                                      status=status,full_iou=full['iou'],hidden_iou=hidden['iou'],full_union=full['union'],hidden_union=hidden['union'],
                                      hidden_volume_queries=int((visibility==3).sum()),unknown_volume_queries=int((visibility==0).sum()),**metrics))
                    meshes[mode][arm]=mesh;path=output/'meshes'/f'{key}_{arm}_{mode}.ply'
                    if len(mesh.faces):
                        temporary=path.with_suffix('.tmp');temporary.write_bytes(mesh.export(file_type='ply'));temporary.replace(path)
                    elif path.exists():path.unlink()
                    print(f'[comparison assess] {i}/{len(objects)} {key} {arm}/{mode}: {status}; surface={metrics["surface_mean_mm"]:.2f}mm',flush=True)
            if figure_needed:
                from .visualize import render_comparison
                render_comparison(truth_mesh,meshes,camera,output/'figures',key,obj['id'])
            group[0]['artifacts']=artifacts(output,key,group,figure_needed)
            atomic_json(target,dict(protocol_hash=protocol['hash'],rows=group,rows_hash=digest(group)));rows+=group
    with (output/'cases.jsonl').open('w') as f:
        for row in rows:f.write(json.dumps(row,allow_nan=False)+'\n')
    arms={a:summarize([dict(r,condition=r['input_mode']) for r in rows if r['arm']==a]) for a in ARMS}
    report=dict(arms=arms,gains=paired_gains(rows),encoder_seed=meta['encoder_seed'],test_objects=len(objects),views=len(views),
                selected_steps={a:states[a]['step'] for a in ARMS},verification_only=verification,protocol=protocol)
    write_report(output,report);print('[comparison assess] Complete: inspect paired gains and matched front/back figures.',flush=True)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['data','checkpoint','cache','runs','output']:p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--views',type=int,choices=[4,24],default=4)
    args=p.parse_args();torch.set_num_threads(2)
    evaluate_comparison(args.data,args.checkpoint,args.cache,args.runs,args.output,DecoderConfig(test_views=args.views))


if __name__=='__main__':main()
