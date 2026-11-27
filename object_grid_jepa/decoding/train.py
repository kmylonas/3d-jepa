"""Train only the local decoder on fixed teacher features and geometry labels."""
import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from ..config import GridConfig
from ..data import atomic_json
from ..model import point_ids
from ..runtime import hardware_report
from ..train import reconcile_history
from .cache import FeatureRecords
from .config import DecoderConfig
from .io import decoder_source_hash
from .model import LocalOccupancyDecoder


def decoder_step(model, optimizer, batch):
    model.train();optimizer.zero_grad(set_to_none=True)
    features, queries, labels = batch
    loss = F.binary_cross_entropy_with_logits(model.logits_from_local(features,queries),labels)
    if not torch.isfinite(loss):raise FloatingPointError('Nonfinite decoder loss; no update performed')
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
    if not torch.isfinite(norm):
        optimizer.zero_grad(set_to_none=True)
        raise FloatingPointError('Nonfinite decoder gradient; no update performed')
    optimizer.step()
    return float(loss.detach())


def save_checkpoint(path, model, optimizer, rng, step, run, **extra):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    value=dict(model=model.state_dict(),optimizer=optimizer.state_dict(),step=step,run=run,
               torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
               generator_rng=rng.bit_generator.state,**extra)
    temporary=path.with_suffix('.tmp');torch.save(value,temporary);temporary.replace(path)


def load_checkpoint(path, model, optimizer, expected):
    state=torch.load(path,map_location=next(model.parameters()).device,weights_only=False)
    if state['run']!=expected:raise ValueError('Decoder source/configuration or data differs; resume refused')
    model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer'])
    torch.set_rng_state(state['torch_rng'].cpu())
    if torch.cuda.is_available() and state['cuda_rng']:
        torch.cuda.set_rng_state_all([v.cpu() for v in state['cuda_rng']])
    rng=np.random.default_rng();rng.bit_generator.state=state['generator_rng']
    return state,rng


def _batch(records, config, rng, device, grid):
    feature_rows=[];query_rows=[];label_rows=[]
    for _ in range(config.objects_per_step):
        obj=records.objects[int(rng.integers(len(records.objects)))]
        features,queries,labels=records.get(obj)
        selected=rng.integers(len(queries),size=config.queries_per_object)
        q=torch.from_numpy(np.array(queries[selected]))
        ids=point_ids(q,grid).numpy()
        feature_rows.append(torch.from_numpy(np.array(features[ids])))
        query_rows.append(q);label_rows.append(torch.from_numpy(np.array(labels[selected])))
    return tuple(torch.cat(rows).to(device) for rows in [feature_rows,query_rows,label_rows])


@torch.no_grad()
def validate_decoder(model, records, chunk=8192):
    model.eval();device=next(model.parameters()).device;losses=[];ious=[]
    for obj in records.objects:
        features,queries,labels=records.get(obj)
        f=torch.as_tensor(np.array(features),device=device);total=0.;intersection=0;union=0
        for start in range(0,len(queries),chunk):
            q=torch.as_tensor(np.array(queries[start:start+chunk]),device=device)
            y=torch.as_tensor(np.array(labels[start:start+chunk]),device=device)
            logits=model(f,q)
            total+=float(F.binary_cross_entropy_with_logits(logits,y,reduction='sum'))
            positive=logits>=0;truth=y.bool()
            intersection+=int((positive&truth).sum());union+=int((positive|truth).sum())
        losses.append(total/len(queries));ious.append(intersection/max(1,union))
    return dict(bce=float(np.mean(losses)),sampled_query_iou=float(np.mean(ious)),objects=len(losses))


def train_decoder(cache, output, config=DecoderConfig(), resume=False, verification=False):
    if not torch.cuda.is_available() and not verification:raise RuntimeError('Decoder training requires the Colab GPU runtime')
    if verification and (config.steps>2 or config.objects_per_step>2 or config.queries_per_object>128):
        raise ValueError('CPU verification is limited to2 updates,2 objects and128 queries/object')
    device=torch.device('cpu' if verification else 'cuda')
    train=FeatureRecords(cache,'train');val=FeatureRecords(cache,'val');metadata=train.manifest
    if metadata['verification_only'] and not verification:raise ValueError('Tiny verification cache cannot train a pilot decoder')
    torch.manual_seed(config.seed)
    if device.type=='cuda':torch.cuda.manual_seed_all(config.seed)
    grid=GridConfig(**metadata['grid'])
    model=LocalOccupancyDecoder(grid,metadata['feature_width'],config.hidden,config.depth).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=config.learning_rate,weight_decay=1e-5)
    rng=np.random.default_rng(config.seed)
    run=dict(config=asdict(config),cache_hash=metadata['hash'],cache_content_hash=train.content_hash,data_hash=metadata['data_hash'],
             jepa_checkpoint_sha256=metadata['checkpoint_sha256'],feature_width=metadata['feature_width'],
             grid=metadata['grid'],source_hash=decoder_source_hash(),verification_only=verification,
             training_features='frozen_full_cloud_teacher',jepa_finetuned=False)
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    start=0;best=float('inf');last_entry=None
    if (output/'last.pt').exists():
        if not resume:raise ValueError('Existing decoder run found; use --resume')
        state,rng=load_checkpoint(output/'last.pt',model,optimizer,run)
        start=state['step'];best=state['best'];last_entry=state.get('last_entry')
    elif resume:raise ValueError('No decoder checkpoint exists to resume')
    elif (output/'run.json').exists() and json.loads((output/'run.json').read_text())!=run:
        raise ValueError('Existing decoder run differs; choose a new directory')
    reconcile_history(output/'history.jsonl',start,last_entry)
    atomic_json(output/'run.json',run);atomic_json(output/'hardware.json',hardware_report())
    print(f'[decoder] Frozen features; training only local MLP. Updates {start+1}..{config.steps}; output={output}',flush=True)
    started=time.monotonic()
    for step in range(start,config.steps):
        warmup=min(100,max(1,config.steps//10))
        lr=config.learning_rate*(step+1)/warmup if step<warmup else (1e-5+.5*(config.learning_rate-1e-5)*(1+math.cos(math.pi*(step-warmup)/max(1,config.steps-warmup-1))))
        for group in optimizer.param_groups:group['lr']=lr
        loss=decoder_step(model,optimizer,_batch(train,config,rng,device,grid))
        entry=dict(step=step+1,loss=loss,learning_rate=lr,elapsed_seconds=time.monotonic()-started)
        if (step+1)%config.validate_every==0 or step+1==config.steps:
            metrics=validate_decoder(model,val,config.query_chunk);entry['validation']=metrics
            if metrics['bce']<best:
                best=metrics['bce']
                save_checkpoint(output/'best.pt',model,optimizer,rng,step+1,run,best=best,last_entry=entry)
            save_checkpoint(output/'last.pt',model,optimizer,rng,step+1,run,best=best,last_entry=entry)
            print(f'[decoder] Validation step {step+1}: BCE={metrics["bce"]:.5f}, query IoU={metrics["sampled_query_iou"]:.3f}; saved checkpoints',flush=True)
        with (output/'history.jsonl').open('a') as stream:stream.write(json.dumps(entry,allow_nan=False)+'\n')
        if step==start or (step+1)%10==0:print(f'[decoder] Step {step+1}/{config.steps}; train BCE={loss:.5f}; lr={lr:.3g}',flush=True)
    return dict(step=config.steps,best_validation_bce=best,verification_only=verification)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--steps',type=int,default=3000);p.add_argument('--resume',action='store_true')
    p.add_argument('--verify-cpu',action='store_true')
    args=p.parse_args();torch.set_num_threads(2)
    config=DecoderConfig(steps=args.steps)
    if args.verify_cpu:config=DecoderConfig(hidden=16,depth=1,steps=args.steps,objects_per_step=1,queries_per_object=32,
                                          cache_queries=256,validate_every=1,mesh_resolution=8,test_views=1,surface_samples=64,query_chunk=64)
    train_decoder(args.cache,args.output,config,args.resume,args.verify_cpu)


if __name__=='__main__':main()
