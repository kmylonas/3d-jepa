"""Deterministic procedural geometry, split manifest, and resumable camera cache."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time
import numpy as np
import trimesh

from .config import DataConfig,GridConfig,digest
from .geometry import backproject,camera,render_depth,sample_surface,cell_ids

FAMILIES=('box','can','bottle')


def atomic_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');temporary.replace(path)


def atomic_npz(path,**arrays):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    with temporary.open('wb') as stream: np.savez_compressed(stream,**arrays)
    temporary.replace(path)


def make_manifest(config=DataConfig()):
    objects=[];rng=np.random.default_rng(config.seed)
    for family in FAMILIES:
        order=rng.permutation(config.per_family)
        ntrain=min(config.per_family-2,max(1,int(.7*config.per_family)))
        nval=min(config.per_family-ntrain-1,max(1,int(.15*config.per_family)))
        splits={int(i):'train' if j<ntrain else 'val' if j<ntrain+nval else 'test' for j,i in enumerate(order)}
        for index in range(config.per_family):
            if family=='box':
                if index%4==0:
                    side=.04 if index==0 else rng.uniform(.04,.08)
                    params=dict(x=side,y=side,z=side)
                else:params=dict(x=rng.uniform(.04,.08),y=rng.uniform(.04,.08),z=rng.uniform(.04,.125))
            elif family=='can':
                params=dict(diameter=.066 if index==0 else rng.uniform(.04,.07),height=.122 if index==0 else rng.uniform(.04,.125))
            else:
                params=dict(diameter=rng.uniform(.04,.07),height=rng.uniform(.06,.125),
                            shoulder=rng.uniform(.60,.75),neck_ratio=rng.uniform(.40,.65))
            params={key:round(float(value),9) for key,value in params.items()}
            geometry_hash=digest(dict(family=family,params=params))
            objects.append(dict(id=f'{family}_{index:03d}',family=family,params=params,
                                split=splits[index],geometry_hash=geometry_hash,
                                yaw=float(rng.uniform(0,2*np.pi)),translation=rng.uniform(-.005,.005,3).tolist(),
                                sample_seed=int(rng.integers(0,2**31))))
    assert len({o['geometry_hash'] for o in objects})==len(objects)
    result=dict(version=1,config=asdict(config),objects=objects,
                training_views=[dict(id=f'train_{i:02d}',azimuth=a,elevation=e) for i,(a,e) in enumerate((a,e) for e in [25,50] for a in range(0,360,30))],
                evaluation_views=[dict(id=f'eval_{i:02d}',azimuth=a,elevation=e) for i,(a,e) in enumerate((a,e) for e in [35,60] for a in range(15,360,30))])
    result['hash']=digest(result)
    return result


def make_mesh(record):
    p=record['params']
    if record['family']=='box':mesh=trimesh.creation.box([p['x'],p['y'],p['z']])
    elif record['family']=='can':mesh=trimesh.creation.cylinder(radius=p['diameter']/2,height=p['height'],sections=64)
    elif record['family']=='bottle':
        h=p['height'];r=p['diameter']/2;neck=r*p['neck_ratio']
        profile=np.array([[0,-h/2],[r,-h/2],[r,h*(p['shoulder']-.5)],[neck,h*.35],[neck,h/2],[0,h/2]])
        mesh=trimesh.creation.revolve(profile,sections=64)
    else:raise ValueError('Unknown family')
    mesh.fix_normals()
    c,s=np.cos(record['yaw']),np.sin(record['yaw'])
    T=np.eye(4);T[:3,:3]=[[c,-s,0],[s,c,0],[0,0,1]];T[:3,3]=record['translation'];mesh.apply_transform(T)
    if not mesh.is_watertight or mesh.volume<=0:raise ValueError('Geometry is not a closed positive-volume mesh')
    if np.any(mesh.bounds<-.08) or np.any(mesh.bounds>.08):raise ValueError('Object exceeds fixed workspace')
    return mesh


def load_manifest(root):
    value=json.loads((Path(root)/'manifest.json').read_text())
    unsigned={k:v for k,v in value.items() if k!='hash'}
    if digest(unsigned)!=value['hash']:raise ValueError('manifest hash mismatch')
    return value


def generate_dataset(root,manifest,limit=None,views=None):
    root=Path(root).resolve();root.mkdir(parents=True,exist_ok=True)
    if (root/'manifest.json').exists() and load_manifest(root)['hash']!=manifest['hash']:
        raise ValueError('Existing dataset manifest differs; use a new directory')
    atomic_json(root/'manifest.json',manifest)
    config=DataConfig(**manifest['config'])
    jobs=[]
    for record in manifest['objects'][:limit]:
        schedules=manifest['evaluation_views']
        if record['split']=='train':schedules=manifest['training_views']+schedules
        jobs.append((record,schedules if views is None else schedules[:views]))
    total=sum(len(schedule) for _,schedule in jobs)
    cached=sum((root/record['id']/(view['id']+'.npz')).exists() for record,schedule in jobs for view in schedule)
    started=time.monotonic();generated=0;last_log=started
    def progress(phase,record=None,view=None,log=False,**extra):
        nonlocal last_log
        now=time.monotonic();elapsed=now-started
        remaining=total-cached-generated
        eta=0. if remaining==0 else remaining*elapsed/generated if generated else None
        status=dict(phase=phase,total_objects=len(jobs),total_views=total,cached_views=cached,
                    generated_views=generated,completed_views=cached+generated,elapsed_seconds=elapsed,
                    eta_seconds=eta,current_object=None if record is None else record['id'],
                    current_view=None if view is None else view['id'],updated_unix_seconds=time.time(),**extra)
        atomic_json(root/'generation_progress.json',status)
        if log or now-last_log>=10:
            eta_text='estimating' if eta is None else f'{eta/60:.1f} min'
            print(f'[data] {phase}: {cached+generated}/{total} views '
                  f'({generated} generated, {cached} reused), elapsed {elapsed/60:.1f} min, render ETA {eta_text}; '
                  f'object={status["current_object"]} view={status["current_view"]}',flush=True)
            last_log=now
    print(f'[data] CPU raycasting: {len(jobs)} objects, {total} camera views; output={root}',flush=True)
    progress('starting',log=True)
    for record,schedules in jobs:
        progress('generating',record,log=True)
        directory=root/record['id'];full_path=directory/'full.npz'
        mesh=make_mesh(record)
        if not full_path.exists():
            full=sample_surface(mesh,config.full_points,record['sample_seed'])
            dense=sample_surface(mesh,config.full_points*4,record['sample_seed']+1)
            cells=set(cell_ids(full,GridConfig()).tolist());dense_cells=set(cell_ids(dense,GridConfig()).tolist())
            atomic_npz(full_path,full=full,vertices=mesh.vertices,faces=mesh.faces,
                       mesh_hash=np.array(digest(dict(vertices=np.round(mesh.vertices,12).tolist(),faces=mesh.faces.tolist()))),
                       coverage_fraction=np.float32(len(cells&dense_cells)/max(1,len(dense_cells))))
        for view in schedules:
            path=directory/(view['id']+'.npz')
            if path.exists():continue
            progress('rendering',record,view)
            cam=camera(view['azimuth'],view['elevation'],config.image_size)
            depth=render_depth(mesh,cam);partial=backproject(depth,cam)
            if len(partial)>config.partial_points:
                seed=int(digest([record['id'],view['id'],config.seed])[:8],16)
                partial=partial[np.random.default_rng(seed).choice(len(partial),config.partial_points,replace=False)]
            atomic_npz(path,partial=partial,depth=depth,K=cam['K'],T_world_from_camera=cam['T_world_from_camera'],
                       T_camera_from_world=cam['T_camera_from_world'])
            generated+=1
            progress('generating',record,view)
    progress('auditing',log=True)
    audit=dataset_audit(root,manifest)
    progress('finished',log=True,audit_complete=audit['complete'])
    return root


def dataset_audit(root,manifest):
    root=Path(root);counts=[];coverage=[];expected=0;invalid=0
    for obj in manifest['objects']:
        expected+=48 if obj['split']=='train' else 24
        full=root/obj['id']/'full.npz'
        if not full.exists():continue
        with np.load(full,allow_pickle=False) as data:
            coverage.append(dict(shape_id=obj['id'],family=obj['family'],fraction=float(data['coverage_fraction']),
                                 mesh_hash=str(data['mesh_hash']) if 'mesh_hash' in data else 'legacy-cache-no-mesh-hash'))
        paths=list((root/obj['id']).glob('train_*.npz'))+list((root/obj['id']).glob('eval_*.npz'))
        for path in paths:
            with np.load(path,allow_pickle=False) as data:count=len(data['partial'])
            counts.append(count);invalid+=int(count<128)
    audit=dict(data_hash=manifest['hash'],cached_objects=len(coverage),expected_objects=len(manifest['objects']),
               cached_views=len(counts),expected_views=expected,complete=len(coverage)==len(manifest['objects']) and len(counts)==expected,
               min_partial_points=min(counts) if counts else None,views_below128_points=invalid,
               min_surface_cell_coverage=min((x['fraction'] for x in coverage),default=None),coverage_by_object=coverage)
    atomic_json(root/'dataset_audit.json',audit);return audit


def load_example(root,shape_id,view_id):
    root=Path(root);manifest=load_manifest(root)
    record=next(o for o in manifest['objects'] if o['id']==shape_id)
    with np.load(root/shape_id/'full.npz',allow_pickle=False) as f:result={key:f[key] for key in f.files}
    with np.load(root/shape_id/(view_id+'.npz'),allow_pickle=False) as f:result.update({key:f[key] for key in f.files})
    result.update(record);result['view_id']=view_id
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--per-family',type=int,default=100);p.add_argument('--seed',type=int,default=42)
    p.add_argument('--limit',type=int);p.add_argument('--views',type=int)
    args=p.parse_args()
    if args.limit is None or args.limit>12:
        import torch
        if not torch.cuda.is_available():raise SystemExit('Bulk generation is for the Colab GPU notebook. Use --limit <=12 for local inspection.')
    generate_dataset(args.output,make_manifest(DataConfig(per_family=args.per_family,seed=args.seed)),args.limit,args.views)


if __name__=='__main__':main()
