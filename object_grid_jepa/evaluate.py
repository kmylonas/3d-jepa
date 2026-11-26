"""Frozen readouts, context/predictor controls, and object-clustered uncertainty."""
import argparse
import copy
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

from .config import model_config
from .data import FAMILIES,atomic_json,load_example,load_manifest
from .geometry import cell_ids,surface_visibility,visibility_groups
from .model import GridJEPA,position_embedding
from .runtime import autocast_context


def donor_map(objects,seed=17):
    """A seeded single-cycle derangement uses IDs only, never family labels."""
    ids=sorted(o['id'] for o in objects)
    if len(ids)<2:raise ValueError('Need at least two objects for context intervention')
    order=np.random.default_rng(seed).permutation(ids).tolist()
    return {key:order[(i+1)%len(order)] for i,key in enumerate(order)}


def canonical_dimensions(obj):
    p=obj['params']
    if obj['family']=='box':return np.array([p['z'],max(p['x'],p['y'])])*1000
    return np.array([p['height'],p['diameter']])*1000


def required_views(root,obj,views):
    missing=[v['id'] for v in views if not (Path(root)/obj['id']/(v['id']+'.npz')).is_file()]
    if missing:raise ValueError(f'Missing declared view cache for {obj["id"]}: {missing}; complete generation first')
    return views


def latent_metrics(value,target,groups,surface,selected=None):
    value=value.float();target=target.float()
    error=F.smooth_l1_loss(value,target,reduction='none').mean(-1).detach().cpu().numpy()
    cosine=F.cosine_similarity(value,target,dim=-1).detach().cpu().numpy()
    selected=np.ones(len(error),bool) if selected is None else np.asarray(selected,bool)
    result={}
    for label,mask in [('surface',surface),('no_sample',~surface),('visible',groups==1),('hidden',groups==2),('mixed',groups==3)]:
        mask=np.asarray(mask)&selected
        result[label]=float(error[mask].mean()) if mask.any() else None
        result[label+'_cosine']=float(cosine[mask].mean()) if mask.any() else None
    return result


def representation_stats(features):
    # Center across OBJECTS at each fixed address before computing rank/variance.
    # Otherwise positional embeddings can look like healthy noncollapsed features.
    delta=(features.float()-features.float().mean(0,keepdim=True)).reshape(-1,features.shape[-1])
    covariance=delta.T@delta/max(1,len(delta));eigenvalues=torch.linalg.eigvalsh(covariance).clamp_min(0)
    total=eigenvalues.sum()
    if float(total)<1e-12:rank=0.
    else:
        probabilities=eigenvalues/total
        rank=float(torch.exp(-(probabilities*probabilities.clamp_min(1e-20).log()).sum()))
    return dict(fixed_cell_variance=float(delta.square().mean()),effective_rank=rank)


@torch.no_grad()
def representation_audit(model,root,objects):
    from .data import make_mesh
    from .geometry import sample_surface
    device=next(model.parameters()).device;teacher=[];student=[];teacher_errors=[];student_errors=[]
    selected=[o for family in FAMILIES for o in [x for x in objects if x['family']==family][:10]]
    for obj in selected:
        with np.load(Path(root)/obj['id']/'full.npz') as data:full=torch.as_tensor(data['full'],device=device)
        independent=torch.as_tensor(sample_surface(make_mesh(obj),len(full),obj['sample_seed']+99999),device=device)
        with autocast_context(device):
            t=F.layer_norm(model.teacher([full])[0][0].float(),(model.config.width,))
            s=F.layer_norm(model.student([full])[0][0].float(),(model.config.width,))
            tr=F.layer_norm(model.teacher([independent])[0][0].float(),(model.config.width,))
            sr=F.layer_norm(model.student([independent])[0][0].float(),(model.config.width,))
        teacher.append(t);student.append(s)
        teacher_errors.append(float((t-tr).abs().mean()));student_errors.append(float((s-sr).abs().mean()))
    return dict(objects=len(selected),teacher=representation_stats(torch.stack(teacher)),student=representation_stats(torch.stack(student)),
                independent_resampling_teacher_mae=float(np.mean(teacher_errors)),independent_resampling_student_mae=float(np.mean(student_errors)))


@torch.no_grad()
def artificial_mask_report(model,random_model,records,mean,coordinate):
    from .model import point_ids
    device=next(model.parameters()).device;donors=donor_map(records.objects);objects={o['id']:o for o in records.objects}
    results=[];rejected=0
    for i,obj in enumerate(records.objects):
        valid=0
        for seed in range(4):
            e=records.example(obj,records.views[0],'block',np.random.default_rng(202000+i*100+seed))
            if e is None:rejected+=1;continue
            valid+=1
            with autocast_context(device):
                context,indices=model.context([e]);prediction=model.predict_context(context,indices)[0]
                target=F.layer_norm(model.teacher([e['full']])[0][0].float(),(model.config.width,))
                random_pred=random_model.predict_context(context,indices)[0]
                other=dict(mode='block',full=records.full(objects[donors[obj['id']]]),mask=e['mask'])
                ctx,idx=model.context([other]);shuffled=model.predict_context(ctx,idx)[0]
            surface=np.zeros(model.config.grid.cells,bool);surface[point_ids(e['full'],model.config.grid).cpu().numpy()]=True
            selected=e['mask'].cpu().numpy();groups=np.zeros(len(surface),np.int8)
            results.append((obj['id'],{name:latent_metrics(value,target,groups,surface,selected) for name,value in
                                      [('trained',prediction),('random_predictor',random_pred),('shuffled_context',shuffled),('mean_target',mean),('coordinate_only',coordinate)]}))
        if not valid:raise ValueError('No accepted artificial masks for held-out object '+obj['id'])
    report=dict(rejected_masks=rejected,objects=len(records.objects),scores={})
    for name in results[0][1]:
        report['scores'][name]={}
        for key in ['surface','no_sample','surface_cosine','no_sample_cosine']:
            rows=[(identity,metric[name][key]) for identity,metric in results if metric[name][key] is not None]
            report['scores'][name][key]=object_bootstrap([v for _,v in rows],[i for i,_ in rows])
    return report


def object_mean(values,ids):
    grouped={}
    for value,key in zip(values,ids):grouped.setdefault(str(key),[]).append(float(value))
    if not grouped:return float('nan')
    return float(np.mean([np.mean(v) for v in grouped.values()]))


def object_bootstrap(values,ids,seed=0,repeats=1000):
    grouped={}
    for value,key in zip(values,ids):grouped.setdefault(str(key),[]).append(float(value))
    if not grouped:return dict(mean=None,lower=None,upper=None,objects=0)
    means=np.array([np.mean(v) for v in grouped.values()]);rng=np.random.default_rng(seed)
    samples=rng.choice(means,(repeats,len(means)),replace=True).mean(1)
    return dict(mean=float(means.mean()),lower=float(np.quantile(samples,.025)),upper=float(np.quantile(samples,.975)),objects=len(means))


def point_statistics(points,grid,width):
    ids=cell_ids(points,grid);features=np.zeros((grid.cells,13),np.float64)
    for index in np.unique(ids):
        p=points[ids==index];local=p-p.mean(0);cov=local.T@local/max(1,len(p))
        features[index]=np.r_[np.log1p(len(p)),p.mean(0)/.08,cov[np.triu_indices(3)]/.08**2,
                               p.min(0)/.08]
    summary=np.r_[features.mean(0),features.std(0),points.min(0)/.08,points.max(0)/.08,
                  points.std(0)/.08]
    return np.pad(summary,(0,max(0,width-len(summary))))[:width].astype(np.float32)


@torch.no_grad()
def randomized_path(model,seed=17):
    device=next(model.parameters()).device
    with torch.random.fork_rng(devices=[device.index or 0] if device.type=='cuda' else []):
        torch.manual_seed(seed);result=copy.deepcopy(model)
        def reset(module):
            if hasattr(module,'reset_parameters'):module.reset_parameters()
        result.context_projection.apply(reset);result.predictor.apply(reset)
        result.predictor_norm.apply(reset);result.output.apply(reset)
        torch.nn.init.trunc_normal_(result.mask_token,std=.02)
    return result.eval()


def fit_coordinate_floor(model,mean,steps=200):
    """Coordinate-only MLP fitted to training-reference per-address targets."""
    device=mean.device
    with torch.random.fork_rng(devices=[device.index or 0] if device.type=='cuda' else []):
        torch.manual_seed(900)
        head=torch.nn.Sequential(torch.nn.Linear(48,48),torch.nn.GELU(),torch.nn.Linear(48,model.config.width)).to(device)
        coords=position_embedding(model.config.grid,48).to(device)
        opt=torch.optim.AdamW(head.parameters(),lr=.003,weight_decay=.0)
        for _ in range(steps):
            opt.zero_grad(set_to_none=True);loss=F.smooth_l1_loss(head(coords),mean.detach());loss.backward();opt.step()
    with torch.no_grad():return head(coords).detach()


def extract(model,random_model,root,objects,views,mean,coordinate_floor,reference_groups=True):
    from .train import Records
    import trimesh
    device=next(model.parameters()).device;grid=model.config.grid
    rows=[];donors=donor_map(objects);by_id={o['id']:o for o in objects}
    for object_number,obj in enumerate(objects):
        available=required_views(root,obj,views)
        print(f'[evaluate] Object {object_number+1}/{len(objects)}: {obj["id"]}, {len(available)} views',flush=True)
        donor=by_id[donors[obj['id']]]
        for view in available:
            item=load_example(root,obj['id'],view['id'])
            if len(item['partial'])<128:raise ValueError(f'Invalid evaluation view {obj["id"]}/{view["id"]}: fewer than128 points')
            full=torch.as_tensor(item['full'],device=device);partial=torch.as_tensor(item['partial'],device=device)
            with torch.no_grad(),autocast_context(device):
                teacher=F.layer_norm(model.teacher([full])[0][0].float(),(model.config.width,))
                context,indices=model.context([dict(mode='camera',partial=partial)])
                predicted=model.predict_context(context,indices)[0].float()
                random_prediction=random_model.predict_context(context,indices)[0].float()
                other=load_example(root,donor['id'],view['id'])
                if len(other['partial'])<128:raise ValueError('Invalid context-donor camera view')
                donor_prediction=model.infer([torch.as_tensor(other['partial'],device=device)])[0].float()
            groups=np.zeros(grid.cells,dtype=np.int8)
            if reference_groups:
                mesh=trimesh.Trimesh(vertices=item['vertices'],faces=item['faces'],process=False)
                cam=dict(K=item['K'],T_world_from_camera=item['T_world_from_camera'],T_camera_from_world=item['T_camera_from_world'])
                visible=surface_visibility(mesh,item['full'],cam)
                groups=visibility_groups(cell_ids(item['full'],grid),visible,grid.cells)
            surface=np.zeros(grid.cells,bool);surface[cell_ids(item['full'],grid)]=True
            vectors={};metrics={}
            for name,value in [('trained',predicted),('random_predictor',random_prediction),
                               ('mean_target',mean),('coordinate_only',coordinate_floor),('teacher_ceiling',teacher)]:
                vectors[name]=value.mean(0).cpu().numpy()
                metrics[name]=latent_metrics(value,teacher,groups,surface)
            vectors['voxel_statistics']=point_statistics(item['partial'],grid,model.config.width)
            if donor_prediction is not None:
                vectors['shuffled_context']=donor_prediction.mean(0).cpu().numpy()
                metrics['shuffled_context']=latent_metrics(donor_prediction,teacher,groups,surface)
            rows.append(dict(shape_id=obj['id'],view_id=view['id'],family=obj['family'],
                             dimensions=canonical_dimensions(obj),donor_shape_id=donor['id'],
                             vectors=vectors,metrics=metrics))
        print(f'evaluation features {object_number+1}/{len(objects)}: {obj["id"]}',flush=True)
    if not rows:raise ValueError('No valid evaluation views; inspect camera point counts')
    return rows


def probe_fit(train,val,name):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression,Ridge
    x=np.stack([r['vectors'][name] for r in train]);y=np.array([FAMILIES.index(r['family']) for r in train])
    xv=np.stack([r['vectors'][name] for r in val]);yv=np.array([FAMILIES.index(r['family']) for r in val])
    dimensions=np.stack([r['dimensions'] for r in train]);dv=np.stack([r['dimensions'] for r in val])
    ids=[r['shape_id'] for r in val];best_class=None;best_reg=None;score=-float('inf');error=float('inf')
    for strength in [.01,.1,1.,10.]:
        classifier=make_pipeline(StandardScaler(),LogisticRegression(C=strength,max_iter=2000,random_state=0))
        classifier.fit(x,y);candidate=object_mean(classifier.predict(xv)==yv,ids)
        if candidate>score:score=candidate;best_class=classifier
        regressor=make_pipeline(StandardScaler(),Ridge(alpha=strength))
        regressor.fit(x,dimensions);candidate=object_mean(np.abs(regressor.predict(xv)-dv).mean(1),ids)
        if candidate<error:error=candidate;best_reg=regressor
    return best_class,best_reg


def readout_report(train,val,test):
    result={};correct_by_arm={};errors_by_arm={}
    ids=[r['shape_id'] for r in test];y=np.array([FAMILIES.index(r['family']) for r in test]);dims=np.stack([r['dimensions'] for r in test])
    for name in train[0]['vectors']:
        print(f'[evaluate] Fitting/scoring readout: {name}',flush=True)
        # The context intervention reuses the clean trained probe, never a refitted donor head.
        fit_name='trained' if name=='shuffled_context' else name
        classifier,regressor=probe_fit(train,val,fit_name)
        x=np.stack([r['vectors'][name] for r in test]);correct=classifier.predict(x)==y
        errors=np.abs(regressor.predict(x)-dims).mean(1)
        correct_by_arm[name]=correct.astype(float);errors_by_arm[name]=errors
        result[name]=dict(family_accuracy=object_bootstrap(correct,ids),dimension_mae_mm=object_bootstrap(errors,ids),
                         per_family={family:object_mean(correct[y==i],np.array(ids)[y==i]) for i,family in enumerate(FAMILIES)})
    # Oracle-size control diagnoses family labels predictable from dimensions alone.
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    best=None;score=-1
    for c in [.01,.1,1.,10.]:
        probe=make_pipeline(StandardScaler(),LogisticRegression(C=c,max_iter=2000))
        probe.fit(np.stack([r['dimensions'] for r in train]),[FAMILIES.index(r['family']) for r in train])
        candidate=object_mean(probe.predict(np.stack([r['dimensions'] for r in val]))==[FAMILIES.index(r['family']) for r in val],[r['shape_id'] for r in val])
        if candidate>score:best=probe;score=candidate
    result['oracle_dimensions_only']=dict(family_accuracy=object_bootstrap(best.predict(dims)==y,ids),available_to_model=False)
    for name in correct_by_arm:
        result[name]['paired_accuracy_gain_of_trained']=object_bootstrap(correct_by_arm['trained']-correct_by_arm[name],ids)
        result[name]['paired_dimension_mae_reduction_mm']=object_bootstrap(errors_by_arm[name]-errors_by_arm['trained'],ids)
    return result


def run_evaluation(args):
    from .train import Records,teacher_reference,seed_all
    from .runtime import hardware_report
    if not torch.cuda.is_available():raise RuntimeError('Full evaluation is a Colab GPU workload; local checks exercise its components only')
    print(f'[evaluate] Loading checkpoint {args.checkpoint}',flush=True)
    device=torch.device('cuda');seed_all(0)
    state=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
    manifest=load_manifest(args.data)
    if state['run']['data_hash']!=manifest['hash']:raise ValueError('Evaluation dataset does not match checkpoint manifest')
    if state['run'].get('verification_only'):raise ValueError('A CPU-verification checkpoint is not a pilot model')
    model=GridJEPA(model_config(state['model_config'])).to(device);model.load_state_dict(state['model']);model.eval()
    random_model=randomized_path(model)
    records=Records(args.data,'train',model.config.grid,device)
    mean,variance=teacher_reference(model,records)
    print('[evaluate] Fitting coordinate-only reference',flush=True)
    coordinate_floor=fit_coordinate_floor(model,mean)
    print('[evaluate] Auditing resampling, variance and rank',flush=True)
    audit=representation_audit(model,args.data,records.objects)
    # Four predeclared train/validation views limit probe extraction cost; test uses all24.
    views_train=manifest['training_views'][::6];views_val=manifest['evaluation_views'][::6]
    objects={split:[o for o in manifest['objects'] if o['split']==split] for split in ['train','val','test']}
    print('[evaluate] Training-split probe features',flush=True)
    train=extract(model,random_model,args.data,objects['train'],views_train,mean,coordinate_floor,False)
    print('[evaluate] Validation-split probe features',flush=True)
    val=extract(model,random_model,args.data,objects['val'],views_val,mean,coordinate_floor,False)
    print('[evaluate] Unseen-object test features',flush=True)
    test=extract(model,random_model,args.data,objects['test'],manifest['evaluation_views'],mean,coordinate_floor)
    readouts=readout_report(train,val,test);latent={}
    for name in test[0]['metrics']:
        latent[name]={}
        for group in test[0]['metrics'][name]:
            selected=[r for r in test if r['metrics'][name].get(group) is not None]
            latent[name][group]=object_bootstrap([r['metrics'][name][group] for r in selected],[r['shape_id'] for r in selected])
    known=[]
    for family in FAMILIES:known.extend([o for o in objects['train'] if o['family']==family][:5])
    print('[evaluate] Known-shape / novel-view diagnostic',flush=True)
    known_test=extract(model,random_model,args.data,known,manifest['evaluation_views'],mean,coordinate_floor,False)
    known_readouts=readout_report(train,val,known_test)
    print('[evaluate] Held-out artificial-mask completion',flush=True)
    masked_report=artificial_mask_report(model,random_model,Records(args.data,'test',model.config.grid,device),mean,coordinate_floor)
    report=dict(condition=state['run']['condition'],checkpoint_step=state['step'],data_hash=manifest['hash'],
                checkpoint_selection=state.get('best'),hardware=hardware_report(),teacher_fixed_cell_variance=variance,
                initial_variance=state['initial_variance'],unseen_objects=readouts,latent_errors=latent,
                artificial_mask_unseen_objects=masked_report,representation_audit=audit,
                known_shapes_new_views=known_readouts,
                protocol=dict(train_probe_views=4,val_probe_views=4,test_views=24,
                              test_objects=len(objects['test']),known_diagnostic_objects=len(known),
                              full_cloud_used_for_inference=False,decoder_trained=False))
    output=Path(args.output);output.mkdir(parents=True,exist_ok=True);atomic_json(output/'results.json',report)
    rows=['# Pilot results','',f'Condition: {report["condition"]}; checkpoint step: {report["checkpoint_step"]}.',
          '','Unseen objects; object-clustered95% bootstrap intervals. A geometry decoder has not been trained.','',
          '| Control | Family accuracy | Dimension MAE (mm) |','|---|---:|---:|']
    for name,value in readouts.items():
        accuracy=value['family_accuracy'];error=value.get('dimension_mae_mm')
        rows.append(f'| {name} | {accuracy["mean"]:.3f} [{accuracy["lower"]:.3f}, {accuracy["upper"]:.3f}] | '+(f'{error["mean"]:.2f}' if error else 'oracle size input')+' |')
    (output/'results.md').write_text('\n'.join(rows)+'\n');print('\n'.join(rows),flush=True)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    torch.set_num_threads(2);run_evaluation(p.parse_args())


if __name__=='__main__':main()
