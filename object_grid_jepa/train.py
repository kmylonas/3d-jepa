"""A/B JEPA training, deterministic validation and resumable optimizer boundaries."""
import argparse
from contextlib import nullcontext
from dataclasses import asdict
import json
import math
from pathlib import Path
import random
import warnings

import numpy as np
import torch
from torch.nn import functional as F

from .config import GridConfig,ModelConfig,digest,model_config
from .data import atomic_json,load_manifest,load_example
from .geometry import cell_ids
from .masking import block_mask
from .model import GridJEPA,balanced_loss
from .runtime import hardware_report,precision_dtype,benchmark_microbatch,autocast_context


def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)


def source_hash():
    return digest({p.name:p.read_text() for p in sorted(Path(__file__).parent.glob('*.py'))})


def reconcile_history(path,checkpoint_step,last_entry=None):
    """Remove interrupted/uncommitted steps; retain one record per saved step."""
    path=Path(path);entries={}
    if path.exists():
        for line in path.read_text().splitlines():
            try:entry=json.loads(line)
            except json.JSONDecodeError:break
            if 0<entry['step']<=checkpoint_step:entries[entry['step']]=entry
    if last_entry is not None and checkpoint_step>0:entries[checkpoint_step]=last_entry
    temporary=path.with_suffix('.tmp')
    temporary.write_text(''.join(json.dumps(entries[k],allow_nan=False)+'\n' for k in sorted(entries)))
    temporary.replace(path)


def optimizer_step(model,optimizer,examples,microbatch,momentum,scaler=None,dtype=torch.float32):
    if not examples:raise ValueError('Empty effective batch')
    optimizer.zero_grad(set_to_none=True);total=0.
    groups={key:dict(sum=0.,examples=0,targets=0) for key in ['surface','no_sample']}
    device=next(model.parameters()).device
    for start in range(0,len(examples),microbatch):
        chunk=examples[start:start+microbatch]
        with torch.autocast(device.type,dtype=dtype,enabled=dtype!=torch.float32):
            pred,target,mask,surface=model(chunk)
            loss=balanced_loss(pred,target,mask,surface)*(len(chunk)/len(examples))
        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss; optimizer/teacher were not updated')
        with torch.no_grad():
            error=F.smooth_l1_loss(pred.detach().float(),F.layer_norm(target.detach().float(),(target.shape[-1],)),reduction='none').mean(-1)
            for i in range(len(chunk)):
                for key,m in [('surface',mask[i]&surface[i]),('no_sample',mask[i]&~surface[i])]:
                    if m.any():
                        groups[key]['sum']+=float(error[i][m].mean());groups[key]['examples']+=1
                        groups[key]['targets']+=int(m.sum())
        total+=float(loss.detach())
        if scaler is not None:scaler.scale(loss).backward()
        else:loss.backward()
    if scaler is not None:scaler.unscale_(optimizer)
    norm=torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.)
    updated=bool(torch.isfinite(norm))
    enabled_scaler=scaler is not None and scaler.is_enabled()
    if not updated:
        # unscale_ recorded overflow for an enabled scaler; update lowers its scale.
        # A disabled scaler's step would call optimizer.step directly, which MUST be skipped.
        if enabled_scaler:scaler.update()
    elif enabled_scaler:
        old_scale=scaler.get_scale();scaler.step(optimizer);scaler.update()
        updated=updated and scaler.get_scale()>=old_scale
    else:optimizer.step()
    if updated:model.update_teacher(momentum)
    optimizer.zero_grad(set_to_none=True)
    diagnostics={key+'_loss':value['sum']/value['examples'] if value['examples'] else None for key,value in groups.items()}
    diagnostics.update({key+'_targets':value['targets'] for key,value in groups.items()})
    return dict(loss=total,gradient_norm=float(norm),updated=updated,**diagnostics)


def save_checkpoint(path,model,optimizer,scaler,step,run,rng,**extra):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    state=dict(model=model.state_dict(),model_config=asdict(model.config),optimizer=optimizer.state_dict(),
               scaler=None if scaler is None else scaler.state_dict(),step=step,run=run,
               torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
               numpy_rng=np.random.get_state(),python_rng=random.getstate(),generator_rng=rng.bit_generator.state,**extra)
    temporary=path.with_suffix('.tmp');torch.save(state,temporary);temporary.replace(path)


def load_checkpoint(path,model,optimizer=None,scaler=None,expected_run=None):
    # Checkpoints are local artifacts produced by this program, not downloaded model weights.
    state=torch.load(path,map_location=next(model.parameters()).device,weights_only=False)
    if state['model_config']!=asdict(model.config) or (expected_run is not None and state['run']!=expected_run):
        raise ValueError('Checkpoint configuration or dataset differs; resume refused')
    model.load_state_dict(state['model'])
    if optimizer is not None:optimizer.load_state_dict(state['optimizer'])
    if scaler is not None and state['scaler'] is not None:scaler.load_state_dict(state['scaler'])
    torch.set_rng_state(state['torch_rng'].cpu());np.random.set_state(state['numpy_rng']);random.setstate(state['python_rng'])
    if torch.cuda.is_available() and state['cuda_rng']:torch.cuda.set_rng_state_all([x.cpu() for x in state['cuda_rng']])
    return state


def validation_score(model_block,mean_block,model_camera,mean_camera,variance,initial_variance):
    numbers=[model_block,mean_block,model_camera,mean_camera,variance,initial_variance]
    if not all(np.isfinite(numbers)) or min(mean_block,mean_camera)<1e-8:return None
    if variance<max(.1*initial_variance,1e-6):return None
    return .5*(model_block/mean_block+model_camera/mean_camera)


class Records:
    def __init__(self,root,split,grid,device='cpu',verify_cpu=False):
        self.root=Path(root);self.manifest=load_manifest(root);self.grid=grid;self.device=device;self.verify_cpu=verify_cpu
        self.objects=[r for r in self.manifest['objects'] if r['split']==split]
        self.views=self.manifest['training_views' if split=='train' else 'evaluation_views']
        self.failures=0;self.attempts=0
        self.by_mode={m:dict(attempts=0,failures=0) for m in ['block','camera']}

    def full(self,obj):
        with np.load(self.root/obj['id']/'full.npz') as data:points=data['full']
        return torch.as_tensor(points,device=self.device)

    def example(self,obj,view,mode,rng):
        self.attempts+=1
        self.by_mode[mode]['attempts']+=1
        full=self.full(obj)
        surface=np.zeros(self.grid.cells,bool);surface[cell_ids(full.cpu().numpy(),self.grid)]=True
        if mode=='block':
            mask=block_mask(surface,self.grid,rng)
            if mask is None:
                self.failures+=1;self.by_mode[mode]['failures']+=1;return None
            return dict(mode='block',full=full,mask=torch.as_tensor(mask,device=self.device),
                        mask_surface_fraction=float(surface[mask].sum()/surface.sum()),mask_volume_cells=int(mask.sum()))
        with np.load(self.root/obj['id']/(view['id']+'.npz')) as data:partial=data['partial']
        if len(partial)<(1 if self.verify_cpu else 128):
            self.failures+=1;self.by_mode[mode]['failures']+=1;return None
        return dict(mode='camera',full=full,partial=torch.as_tensor(partial,device=self.device))

    def batch(self,count,condition,rng):
        modes=['block']*count if condition=='block' else ['block']*(count//2)+['camera']*(count-count//2)
        rng.shuffle(modes);result=[]
        for mode in modes:
            for _ in range(200):
                obj=self.objects[int(rng.integers(len(self.objects)))];view=self.views[int(rng.integers(len(self.views)))]
                example=self.example(obj,view,mode,rng)
                if example is not None:result.append(example);break
            else:raise RuntimeError('Too many rejected masks/views; inspect data and mask distribution')
        return result


@torch.no_grad()
def teacher_reference(model,records,audit_count=30):
    reference=None;audit=[];by_family={}
    print(f'[train] Teacher reference: {len(records.objects)} complete clouds',flush=True)
    for number,obj in enumerate(records.objects,1):
        with autocast_context(next(model.parameters()).device):
            features=model.teacher([records.full(obj)])[0][0]
        features=F.layer_norm(features.float(),(features.shape[-1],))
        reference=features.clone() if reference is None else reference+features
        count=by_family.get(obj['family'],0)
        if count<audit_count//3:audit.append(features);by_family[obj['family']]=count+1
        if number==1 or number%25==0 or number==len(records.objects):
            print(f'[train] Teacher reference {number}/{len(records.objects)}: {obj["id"]}',flush=True)
    if reference is None:raise ValueError('No training objects for teacher reference')
    variance=float(torch.stack(audit).var(dim=0,unbiased=False).mean())
    return reference/len(records.objects),variance


@torch.no_grad()
def validate(model,train_records,val_records):
    was_training=model.training;model.eval()
    mean,variance=teacher_reference(model,train_records)
    losses={'block':[],'camera':[]};floors={'block':[],'camera':[]};rejected=0
    for i,obj in enumerate(val_records.objects):
        per_shape={mode:[] for mode in losses};per_floor={mode:[] for mode in losses}
        for v in [0,6,12,18]:
            view=val_records.views[v%len(val_records.views)]
            for mode in losses:
                e=val_records.example(obj,view,mode,np.random.default_rng(70000+i*101+v))
                if e is None:rejected+=1;continue
                with autocast_context(next(model.parameters()).device):pred,target,mask,surface=model([e])
                per_shape[mode].append(float(balanced_loss(pred,target,mask,surface)))
                per_floor[mode].append(float(balanced_loss(mean[None],target,mask,surface)))
        for mode in losses:
            if not per_shape[mode]:raise RuntimeError(f'No valid {mode} validation examples for {obj["id"]}')
            losses[mode].append(np.mean(per_shape[mode]));floors[mode].append(np.mean(per_floor[mode]))
    model.train(was_training)
    return dict(block=float(np.mean(losses['block'])),camera=float(np.mean(losses['camera'])),
                mean_block=float(np.mean(floors['block'])),mean_camera=float(np.mean(floors['camera'])),
                variance=variance,rejected=rejected)


def learning_rate(step,steps):
    warmup=min(250,max(1,steps//10))
    if step<warmup:return 3e-4*(step+1)/warmup
    progress=(step-warmup)/max(1,steps-warmup-1)
    return 3e-6+.5*(3e-4-3e-6)*(1+math.cos(math.pi*progress))


def run_training(args):
    report=hardware_report();verify=args.verify_cpu
    print(f'[train] Starting {args.condition}; hardware={json.dumps(report)}',flush=True)
    if not report['cuda'] and not verify:raise RuntimeError('Training belongs on the Colab GPU runtime; local verification only uses --verify-cpu')
    if verify and (args.steps>2 or args.effective_batch>2):raise ValueError('CPU verification is limited to two steps/batch2; not a pilot training run')
    device=torch.device('cpu' if verify else 'cuda');dtype=torch.float32 if verify else precision_dtype(report)
    cfg=ModelConfig(grid=GridConfig(size=4),width=24,depth=1,predictor_width=24,predictor_depth=1) if verify else ModelConfig()
    manifest=load_manifest(args.data)
    if verify and manifest['config']['full_points']>512:raise ValueError('CPU verification requires the tiny verification dataset, not the pilot dataset')
    seed_all(args.seed);model=GridJEPA(cfg).to(device)
    train=Records(args.data,'train',cfg.grid,device,verify);val=Records(args.data,'val',cfg.grid,device,verify)
    if args.smoke:
        train.objects=[o for family in ['box','can','bottle'] for o in [x for x in train.objects if x['family']==family][:4]]
        val.objects=[o for family in ['box','can','bottle'] for o in [x for x in val.objects if x['family']==family][:2]]
    run=dict(data_hash=manifest['hash'],condition=args.condition,seed=args.seed,steps=args.steps,validate_every=args.validate_every,
             effective_batch=args.effective_batch,source_hash=source_hash(),verification_only=verify,smoke=args.smoke)
    output=Path(args.output).resolve();output.mkdir(parents=True,exist_ok=True)
    if (output/'last.pt').exists() and not args.resume:raise ValueError('Existing run found; use --resume or a new output directory')
    rng=np.random.default_rng(args.seed+100)
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=3e-4,betas=(.9,.95),weight_decay=.04)
    scaler=torch.amp.GradScaler('cuda') if device.type=='cuda' and dtype==torch.float16 else None
    initial=0;best=None;initial_variance=None
    last_entry=None;skipped=0
    if args.resume:
        state=load_checkpoint(output/'last.pt',model,optimizer,scaler,run);initial=state['step']
        rng.bit_generator.state=state['generator_rng'];best=state['best'];initial_variance=state['initial_variance']
        counters=state.get('counters')
        if counters:
            train.attempts=counters['attempts'];train.failures=counters['failures'];train.by_mode=counters['by_mode']
        skipped=state.get('skipped_updates',0);last_entry=state.get('last_entry')
        print(f'[train] Resuming at update {initial}/{args.steps}',flush=True)
    elif (output/'run.json').exists():
        previous=json.loads((output/'run.json').read_text())
        if any(previous.get(key)!=value for key,value in run.items()):raise ValueError('Existing run configuration differs; use a new output directory')
    reconcile_history(output/'history.jsonl',initial,last_entry)
    if initial_variance is None:_,initial_variance=teacher_reference(model,train)
    microbatch=args.microbatch
    if microbatch is None:
        print('[train] Measuring GPU microbatch memory',flush=True)
        sample=train.batch(1,'mixed',np.random.default_rng(123))[0]
        benchmark=benchmark_microbatch(model,sample,args.effective_batch)
        microbatch=benchmark['microbatch'];atomic_json(output/'hardware.json',benchmark)
    else:
        if not 1<=microbatch<=args.effective_batch:raise ValueError('Invalid microbatch')
        atomic_json(output/'hardware.json',dict(**report,microbatch=microbatch,manual_microbatch=True))
    atomic_json(output/'run.json',dict(**run,model_config=asdict(cfg),initial_variance=initial_variance))
    print(f'[train] Updates {initial+1}..{args.steps}; microbatch={microbatch}; '
          f'effective batch={args.effective_batch}; checkpoints={output}',flush=True)
    for step in range(initial,args.steps):
        examples=train.batch(args.effective_batch,args.condition,rng)
        lr=learning_rate(step,args.steps)
        for group in optimizer.param_groups:group['lr']=lr
        for retry in range(5):
            result=optimizer_step(model,optimizer,examples,microbatch,.996+.004*step/max(1,args.steps-1),scaler,dtype)
            if result['updated']:break
            skipped+=1
        else:raise FloatingPointError('Five skipped updates on the same batch; inspect precision/gradients. Teacher and optimizer step were not advanced.')
        block_examples=[e for e in examples if e['mode']=='block']
        entry=dict(step=step+1,lr=lr,mask_skip_rate=train.failures/max(1,train.attempts),
                   rejection_by_mode={m:dict(**v,rate=v['failures']/max(1,v['attempts'])) for m,v in train.by_mode.items()},
                   block_surface_fractions=[e['mask_surface_fraction'] for e in block_examples],
                   block_volume_cells=[e['mask_volume_cells'] for e in block_examples],skipped_updates=skipped,**result)
        if (step+1)%args.validate_every==0 or step+1==args.steps:
            print(f'[train] Validation at update {step+1}/{args.steps}',flush=True)
            metrics=validate(model,train,val)
            score=validation_score(metrics['block'],metrics['mean_block'],metrics['camera'],metrics['mean_camera'],metrics['variance'],initial_variance)
            entry.update(validation=metrics,selection_score=score)
            candidate=None if score is None else (score,metrics['camera']/metrics['mean_camera'],step+1)
            if candidate is not None and (best is None or tuple(candidate)<tuple(best)):
                best=candidate
                save_checkpoint(output/'best.pt',model,optimizer,scaler,step+1,run,rng,best=best,initial_variance=initial_variance,last_entry=entry,
                                counters=dict(attempts=train.attempts,failures=train.failures,by_mode=train.by_mode),skipped_updates=skipped)
            save_checkpoint(output/'last.pt',model,optimizer,scaler,step+1,run,rng,best=best,initial_variance=initial_variance,last_entry=entry,
                            counters=dict(attempts=train.attempts,failures=train.failures,by_mode=train.by_mode),skipped_updates=skipped)
            print(f'[train] Saved checkpoint: {output/"last.pt"}; selection score={score}',flush=True)
        with (output/'history.jsonl').open('a') as stream:stream.write(json.dumps(entry,allow_nan=False)+'\n')
        if step==initial or (step+1)%10==0 or 'validation' in entry:print(json.dumps(entry,allow_nan=False),flush=True)
    if any(v['failures']/max(1,v['attempts'])>.05 for v in train.by_mode.values()):warnings.warn('A masking mode has skip rate>5%; inspect history before interpreting this run')
    return model


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--condition',choices=['block','mixed'],required=True);p.add_argument('--steps',type=int,default=5000)
    p.add_argument('--seed',type=int,default=0);p.add_argument('--effective-batch',type=int,default=16)
    p.add_argument('--microbatch',type=int);p.add_argument('--validate-every',type=int,default=250)
    p.add_argument('--resume',action='store_true');p.add_argument('--verify-cpu',action='store_true')
    p.add_argument('--smoke',action='store_true',help='12 training shapes,6 validation shapes; scientific grid/model unchanged')
    args=p.parse_args()
    if min(args.steps,args.effective_batch,args.validate_every)<1:p.error('Steps, batch and validation interval must be positive')
    torch.set_num_threads(2);run_training(args)


if __name__=='__main__':main()
