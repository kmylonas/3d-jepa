"""Runtime inventory and measured CUDA batch selection; scientific config stays fixed."""
import gc
import importlib.metadata
import json
import platform
import torch


def cuda_precision():
    """Select native BF16 only; newer PyTorch may report emulated BF16 on a T4."""
    if torch.cuda.get_device_capability()[0]<8:return 'fp16'
    try:supported=torch.cuda.is_bf16_supported(including_emulation=False)
    except TypeError:
        # Older supported PyTorch releases have no including_emulation argument.
        supported=torch.cuda.is_bf16_supported()
    return 'bf16' if supported else 'fp16'


def hardware_report():
    report=dict(python=platform.python_version(),torch=torch.__version__,cuda=torch.cuda.is_available(),
                versions={name:importlib.metadata.version(name) for name in ['numpy','trimesh','rtree','matplotlib','scikit-learn']})
    if report['cuda']:
        free,total=torch.cuda.mem_get_info()
        report.update(gpu=torch.cuda.get_device_name(),free_vram_gib=free/2**30,total_vram_gib=total/2**30,
                      compute_capability=list(torch.cuda.get_device_capability()),precision=cuda_precision())
    else:report.update(gpu=None,precision='float32')
    return report


def precision_dtype(report):
    return {'bf16':torch.bfloat16,'fp16':torch.float16,'float32':torch.float32}[report['precision']]


def autocast_context(device):
    device=torch.device(device)
    dtype=precision_dtype(dict(precision=cuda_precision())) if device.type=='cuda' else torch.float32
    return torch.autocast(device.type,dtype=dtype,enabled=device.type=='cuda')


def benchmark_microbatch(model,example,effective_batch=16):
    if next(model.parameters()).device.type!='cuda':
        raise RuntimeError('Full batch benchmarking requires the Colab CUDA runtime')
    report=hardware_report();dtype=precision_dtype(report);chosen=None;trials=[]
    # Worst supported input length: almost every context cell plus all grid queries.
    worst=dict(example,mode='block',mask=torch.zeros(model.config.grid.cells,dtype=torch.bool,device='cuda'))
    worst['mask'][0]=True
    def trial(batch):
        with torch.autocast('cuda',dtype=dtype):
            from .model import balanced_loss
            pred,target,mask,surface=model([worst]*batch)
            loss=balanced_loss(pred,target,mask,surface)
        loss.backward();torch.cuda.synchronize()
        return torch.cuda.max_memory_allocated()

    for batch in [1,2,4,8,16]:
        if batch>effective_batch:break
        torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
        try:
            print(f'[runtime] Testing microbatch={batch}, precision={report["precision"]}',flush=True)
            peak=trial(batch);total=torch.cuda.get_device_properties(0).total_memory
            trials.append(dict(microbatch=batch,peak_gib=peak/2**30))
            print(f'[runtime] Microbatch={batch}: peak={peak/2**30:.2f} GiB, total={total/2**30:.2f} GiB',flush=True)
            if peak>total*.70:break
            chosen=batch
        except torch.cuda.OutOfMemoryError:
            print(f'[runtime] Microbatch={batch} exhausted GPU memory; using a smaller measured batch',flush=True)
            trials.append(dict(microbatch=batch,oom=True));break
        finally:
            model.zero_grad(set_to_none=True)
            gc.collect();torch.cuda.empty_cache()
    if chosen is None:raise RuntimeError('Microbatch 1 did not fit with memory headroom. Scientific grid/model were NOT reduced; revise explicitly.')
    return dict(**report,microbatch=chosen,trials=trials,scientific_config_unchanged=True)


if __name__=='__main__':print(json.dumps(hardware_report(),indent=2))
