"""Train only the local decoder on frozen full-cloud student features."""
import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from ..config import GridConfig
from ..data import atomic_json
from ..runtime import hardware_report
from ..train import reconcile_history
from ..decoding.config import DecoderConfig
from ..decoding.model import LocalOccupancyDecoder
from ..decoding.train import decoder_step,validate_decoder,save_checkpoint,load_checkpoint,_batch
from .cache import Records
from .common import source_hash


def train_decoder(cache,output,config=DecoderConfig(),resume=False,verification=False):
    if not torch.cuda.is_available() and not verification:raise RuntimeError('Use the Colab GPU runtime for training')
    if verification and (config.steps>2 or config.objects_per_step>2 or config.queries_per_object>128):raise ValueError('CPU verification permits2 tiny updates')
    device=torch.device('cpu' if verification else 'cuda');training=Records(cache,'train');validation=Records(cache,'val');meta=training.manifest
    if meta['verification_only']!=verification:raise ValueError('Cannot mix verification/pilot artifacts')
    torch.manual_seed(config.seed);rng=np.random.default_rng(config.seed)
    grid=GridConfig(**meta['grid']);model=LocalOccupancyDecoder(grid,meta['feature_width'],config.hidden,config.depth).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=config.learning_rate,weight_decay=1e-5)
    run=dict(config=asdict(config),cache_hash=meta['hash'],cache_content_hash=training.content_hash,data_hash=meta['data_hash'],
             jepa_checkpoint_sha256=meta['checkpoint_sha256'],jepa_step=meta['checkpoint_step'],grid=meta['grid'],feature_width=meta['feature_width'],
             source_hash=source_hash(),verification_only=verification,training_features='frozen_student_full_cloud',
             predictor_used=False,jepa_finetuned=False,token_policy=meta['token_policy'])
    output=Path(output);output.mkdir(parents=True,exist_ok=True);start=0;best=float('inf');last_entry=None
    if (output/'last.pt').exists():
        if not resume:raise ValueError('Existing student decoder; use --resume')
        state,rng=load_checkpoint(output/'last.pt',model,optimizer,run);start=state['step'];best=state['best'];last_entry=state.get('last_entry')
    elif resume:raise ValueError('No decoder checkpoint to resume')
    if (output/'run.json').exists() and json.loads((output/'run.json').read_text())!=run:raise ValueError('Student decoder configuration differs')
    reconcile_history(output/'history.jsonl',start,last_entry);atomic_json(output/'run.json',run);atomic_json(output/'hardware.json',hardware_report())
    print(f'[student decoder] Frozen final student; full-cloud features only. Updates {start+1}..{config.steps}',flush=True)
    started=time.monotonic()
    for step in range(start,config.steps):
        warmup=min(100,max(1,config.steps//10))
        lr=config.learning_rate*(step+1)/warmup if step<warmup else 1e-5+.5*(config.learning_rate-1e-5)*(1+math.cos(math.pi*(step-warmup)/max(1,config.steps-warmup-1)))
        for group in optimizer.param_groups:group['lr']=lr
        loss=decoder_step(model,optimizer,_batch(training,config,rng,device,grid))
        entry=dict(step=step+1,loss=loss,learning_rate=lr,elapsed_seconds=time.monotonic()-started)
        if (step+1)%config.validate_every==0 or step+1==config.steps:
            metrics=validate_decoder(model,validation,config.query_chunk);entry['validation']=metrics
            if metrics['bce']<best:
                best=metrics['bce'];save_checkpoint(output/'best.pt',model,optimizer,rng,step+1,run,best=best,last_entry=entry)
            save_checkpoint(output/'last.pt',model,optimizer,rng,step+1,run,best=best,last_entry=entry)
            print(f'[student decoder] Validation {step+1}: full-cloud BCE={metrics["bce"]:.5f}, query IoU={metrics["sampled_query_iou"]:.3f}; checkpoint saved',flush=True)
        with (output/'history.jsonl').open('a') as f:f.write(json.dumps(entry,allow_nan=False)+'\n')
        if step==start or (step+1)%10==0:print(f'[student decoder] Step {step+1}/{config.steps}; train BCE={loss:.5f}',flush=True)
    return dict(step=config.steps,best_validation_bce=best,verification_only=verification)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--steps',type=int,default=3000);p.add_argument('--resume',action='store_true')
    args=p.parse_args();torch.set_num_threads(2)
    train_decoder(args.cache,args.output,DecoderConfig(steps=args.steps),args.resume)


if __name__=='__main__':main()
