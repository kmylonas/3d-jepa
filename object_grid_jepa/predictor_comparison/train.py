"""Fit three separate geometry heads with identical initialization and schedules."""
import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from ..config import GridConfig,digest
from ..data import atomic_json
from ..runtime import hardware_report
from ..train import reconcile_history
from ..decoding.config import DecoderConfig
from ..decoding.model import LocalOccupancyDecoder
from ..decoding.train import decoder_step,validate_decoder,save_checkpoint,load_checkpoint,_batch
from .cache import Records
from .common import ARMS,source_hash,state_hash,extraction_signature,file_sha256


def train_decoders(cache,output,config=DecoderConfig(),verification=False):
    if not torch.cuda.is_available() and not verification:raise RuntimeError('Train comparison decoders in the Colab GPU runtime')
    if verification and (config.steps>2 or config.objects_per_step>2 or config.queries_per_object>128):raise ValueError('CPU verification permits2 tiny updates')
    output=Path(output);output.mkdir(parents=True,exist_ok=True);device=torch.device('cpu' if verification else 'cuda');reports={}
    for arm in ARMS:
        records=Records(cache,arm,'train');validation=Records(cache,arm,'val');meta=records.manifest
        if meta['verification_only']!=verification:raise ValueError('Cannot mix verification/pilot artifacts')
        runtime=extraction_signature(device)
        if runtime!=meta['extraction']:raise ValueError('Decoder runtime/precision differs from frozen feature extraction')
        torch.manual_seed(config.seed);rng=np.random.default_rng(config.seed)
        model=LocalOccupancyDecoder(GridConfig(**meta['grid']),meta['feature_width'],config.hidden,config.depth).to(device)
        optimizer=torch.optim.AdamW(model.parameters(),lr=config.learning_rate,weight_decay=1e-5)
        run=dict(arm=arm,encoder_pretrained=arm!='random',encoder_finetuned=False,predictor_used=arm=='predictor',
                 pathway_hash=meta['pathway_hashes'][arm],token_policy=meta['token_policies'][arm],
                 feature_normalization=meta['feature_normalization'][arm],encoder_seed=meta['encoder_seed'],reference_checkpoint_sha256=meta['checkpoint_sha256'],
                 jepa_step=meta['checkpoint_step'],source_hash=source_hash(),cache_hash=meta['hash'],cache_content_hash=records.content_hash,
                 supervision_hash=records.supervision_hash,initial_decoder_hash=state_hash(model.state_dict()),batch_seed=config.seed,
                 data_hash=meta['data_hash'],config=asdict(config),grid=meta['grid'],feature_width=meta['feature_width'],
                 training_input='full_cloud',decoder_runtime=runtime,verification_only=verification)
        folder=output/arm;folder.mkdir(exist_ok=True);start=0;best=float('inf');last=None
        if (folder/'last.pt').exists():
            state,rng=load_checkpoint(folder/'last.pt',model,optimizer,run);start=state['step'];best=state['best'];last=state.get('last_entry')
        if (folder/'run.json').exists() and json.loads((folder/'run.json').read_text())!=run:raise ValueError('Comparison training configuration differs')
        reconcile_history(folder/'history.jsonl',start,last);atomic_json(folder/'run.json',run);atomic_json(folder/'hardware.json',hardware_report())
        print(f'[comparison train] {arm}: frozen {arm} pathway; separate fitted decoder; updates {start+1}..{config.steps}',flush=True)
        started=time.monotonic()
        for step in range(start,config.steps):
            warmup=min(100,max(1,config.steps//10))
            lr=config.learning_rate*(step+1)/warmup if step<warmup else 1e-5+.5*(config.learning_rate-1e-5)*(1+math.cos(math.pi*(step-warmup)/max(1,config.steps-warmup-1)))
            for group in optimizer.param_groups:group['lr']=lr
            loss=decoder_step(model,optimizer,_batch(records,config,rng,device,model.grid))
            entry=dict(step=step+1,loss=loss,learning_rate=lr,elapsed_seconds=time.monotonic()-started)
            if (step+1)%config.validate_every==0 or step+1==config.steps:
                metrics=validate_decoder(model,validation,config.query_chunk);entry['validation']=metrics
                if metrics['bce']<best:
                    best=metrics['bce'];save_checkpoint(folder/'best.pt',model,optimizer,rng,step+1,run,best=best,last_entry=entry)
                    atomic_json(folder/'selection.json',dict(step=step+1,validation_bce=best,run_hash=digest(run),
                                checkpoint_sha256=file_sha256(folder/'best.pt')))
                save_checkpoint(folder/'last.pt',model,optimizer,rng,step+1,run,best=best,last_entry=entry)
                print(f'[comparison validation] {arm} step {step+1}: full-cloud BCE={metrics["bce"]:.5f}, IoU={metrics["sampled_query_iou"]:.3f}',flush=True)
            with (folder/'history.jsonl').open('a') as f:f.write(json.dumps(entry,allow_nan=False)+'\n')
            if step==start or (step+1)%10==0:print(f'[comparison train] {arm} step {step+1}/{config.steps}; BCE={loss:.5f}',flush=True)
        reports[arm]=dict(step=config.steps,best_validation_bce=best,initial_decoder_hash=run['initial_decoder_hash'])
        del model,optimizer
    if len({reports[a]['initial_decoder_hash'] for a in ARMS})!=1:raise ValueError('Decoder initialization was not matched')
    shutil.copy2(Path(cache)/'random_encoder.pt',output/'random_encoder.pt')
    atomic_json(output/'matched_training.json',reports)
    return reports


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--steps',type=int,default=3000)
    args=p.parse_args();torch.set_num_threads(2);train_decoders(args.cache,args.output,DecoderConfig(steps=args.steps))


if __name__=='__main__':main()
