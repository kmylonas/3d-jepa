"""Build the GitHub-backed Colab notebook and an optional source-only archive."""
import argparse
import hashlib
import inspect
import json
from pathlib import Path
import queue
import shutil
import stat
import subprocess
import sys
import threading
import time
import zipfile

ROOT=Path(__file__).resolve().parents[1]


def safe_extract(archive,destination):
    destination=Path(destination).resolve()
    with zipfile.ZipFile(archive) as bundle:
        if sum(i.file_size for i in bundle.infolist())>64*2**20:raise ValueError('Source archive too large')
        for info in bundle.infolist():
            target=(destination/info.filename).resolve()
            if not target.is_relative_to(destination) or stat.S_ISLNK(info.external_attr>>16):
                raise ValueError('Unsafe archive path')
        manifest=json.loads(bundle.read('bundle-manifest.json'))
        if set(bundle.namelist())!=set(manifest['files'])|{'bundle-manifest.json'}:raise ValueError('Bundle file manifest differs')
        for name,sha in manifest['files'].items():
            if hashlib.sha256(bundle.read(name)).hexdigest()!=sha:raise ValueError('Bundle checksum differs')
        destination.mkdir(parents=True,exist_ok=True);bundle.extractall(destination)


def verify_source(work):
    work=Path(work).resolve();manifest=json.loads((work/'bundle-manifest.json').read_text())
    for name,sha in manifest['files'].items():
        path=(work/name).resolve()
        if not path.is_relative_to(work) or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=sha:
            raise ValueError('Extracted source checksum differs; use a fresh workspace for a different source version')
    return work


def initialize_source(work,upload):
    work=Path(work).resolve()
    if (work/'bundle-manifest.json').is_file():return verify_source(work)
    uploaded=upload();archives=[name for name in uploaded if name.endswith('.zip')]
    if len(archives)!=1:raise ValueError('Upload exactly the accompanying source zip')
    safe_extract(Path(archives[0]).resolve(),work)
    return verify_source(work)


def initialize_git_source(work,repository,ref):
    """Clone once; restarts retain the recorded commit and reject edited source."""
    work=Path(work).resolve()
    if not (work/'.git').is_dir():
        if work.exists() and any(work.iterdir()):
            raise ValueError('Source directory is not a Git repository; choose a fresh directory')
        subprocess.run(['git','clone','--no-checkout',repository,str(work)],check=True)
        subprocess.run(['git','-C',str(work),'checkout','--detach',ref],check=True)
    def git(*arguments):
        return subprocess.check_output(['git','-C',str(work),*arguments],text=True).strip()
    if git('remote','get-url','origin')!=repository:
        raise ValueError('Existing source belongs to a different repository; choose a fresh directory')
    if git('status','--porcelain','--untracked-files=no'):
        raise ValueError('Tracked source was modified; restore it or choose a fresh directory')
    metadata=dict(repository=repository,requested_ref=ref,commit=git('rev-parse','HEAD'))
    record=work/'source_git_revision.json'
    if record.exists() and json.loads(record.read_text())!=metadata:
        raise ValueError('Source revision differs from the recorded run; choose a fresh directory')
    record.write_text(json.dumps(metadata,indent=2)+'\n')
    return work


def configure_storage(work,drive_root=None):
    """Keep generated clouds local; optionally persist only experiment outputs."""
    work=Path(work).resolve()
    data=work/'artifacts'/'data'
    artifacts=Path(drive_root).resolve() if drive_root is not None else work/'artifacts'
    data.mkdir(parents=True,exist_ok=True);artifacts.mkdir(parents=True,exist_ok=True)
    shutil.copy2(work/'source_git_revision.json',artifacts/'source_git_revision.json')
    return data,artifacts


def package_results(work,data,artifacts):
    """Export checkpoints/diagnostics and metadata, never point-cloud caches."""
    work=Path(work);data=Path(data);artifacts=Path(artifacts)
    result=work/'object_grid_jepa_results.zip'
    metadata={'dataset_manifest.json':data/'manifest.json',
              'dataset_audit.json':data/'dataset_audit.json',
              'source_git_revision.json':work/'source_git_revision.json'}
    with zipfile.ZipFile(result,'w',compression=zipfile.ZIP_DEFLATED) as archive:
        for path in artifacts.rglob('*'):
            relative=path.relative_to(artifacts)
            if (path.is_file() and 'data' not in relative.parts and path.suffix not in {'.npz','.npy'}
                    and path.name!=result.name and str(relative) not in metadata):
                archive.write(path,relative)
        for name,path in metadata.items():archive.write(path,name)
    shutil.copy2(result,artifacts/result.name)
    return result


def run_command(module,*arguments,log_dir=None,heartbeat_seconds=15.):
    """Forward live child output into notebook output and optional persistent logs."""
    if heartbeat_seconds<=0:raise ValueError('Heartbeat interval must be positive')
    started=time.monotonic();log=None
    if log_dir is not None:
        directory=Path(log_dir);directory.mkdir(parents=True,exist_ok=True)
        log=(directory/f'{module}_{time.time_ns()}.log').open('w')
    def display_line(line):
        try:
            entry=json.loads(line)
            if not isinstance(entry,dict) or not {'step','loss'}.issubset(entry):return line
            fields=[f'[train] step {entry["step"]}',f'loss {entry["loss"]:.5g}']
            for key,label in [('surface_loss','surface'),('no_sample_loss','no-sample'),('gradient_norm','grad')]:
                if key in entry:fields.append(f'{label} {entry[key]:.4g}')
            if 'mask_skip_rate' in entry:fields.append(f'masks rejected {100*entry["mask_skip_rate"]:.2f}%')
            if 'skipped_updates' in entry:fields.append(f'updates skipped {entry["skipped_updates"]}')
            if entry.get('updated') is False:fields.append('UPDATE SKIPPED')
            result=' | '.join(fields)+'\n'
            if 'validation' in entry:
                metrics=entry['validation'];ratios=[]
                for mode in ['block','camera']:
                    baseline=metrics['mean_'+mode]
                    value=f'{metrics[mode]/baseline:.2f}' if baseline>1e-8 else 'n/a'
                    ratios.append(f'{mode}/baseline {value}')
                score=entry.get('selection_score')
                eligibility='checkpoint ineligible' if score is None else f'selection {score:.3g} (eligible under current guard)'
                result+=(f'[validation] step {entry["step"]} | '+ ' | '.join(ratios)
                         +f' | variance {metrics["variance"]:.4g} | {eligibility}\n')
            return result
        except (ValueError,TypeError,KeyError):
            return line  # Unexpected output remains visible verbatim.
    def emit(line):
        print(display_line(line),end='',flush=True)
        if log is not None:log.write(line);log.flush()
    command=[sys.executable,'-u','-m',module,*map(str,arguments)]
    emit(f'[{module}] starting: {" ".join(command)}\n')
    if module=='object_grid_jepa.train':
        emit('[train] Validation model/baseline ratios below 1 beat the mean-feature baseline. '
             'Checkpoint eligibility alone does not establish useful features. Full diagnostics remain in the disk logs.\n')
    try:
        with subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1) as process:
            output=queue.Queue()
            def read_output():
                try:
                    for line in process.stdout:output.put(line)
                finally:output.put(None)
            reader=threading.Thread(target=read_output,daemon=True);reader.start()
            try:
                while True:
                    try:line=output.get(timeout=heartbeat_seconds)
                    except queue.Empty:
                        emit(f'[{module}] still running; elapsed {(time.monotonic()-started)/60:.1f} min (no new output)\n')
                        continue
                    if line is None:break
                    emit(line)
                code=process.wait()
            except BaseException:
                process.terminate()
                try:process.wait(timeout=5)
                except subprocess.TimeoutExpired:process.kill();process.wait()
                emit(f'[{module}] interrupted; child stopped. Completed cache/checkpoint files remain.\n')
                raise
            finally:reader.join(timeout=1)
        emit(f'[{module}] exited with code {code}; elapsed {(time.monotonic()-started)/60:.1f} min\n')
        if code:raise subprocess.CalledProcessError(code,command)
    finally:
        if log is not None:log.close()


def build_notebook(path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    cells=[]
    def markdown(text):cells.append(dict(cell_type='markdown',metadata={},source=text.splitlines(keepends=True)))
    def code(text):cells.append(dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=text.splitlines(keepends=True)))
    markdown('''# Object-grid JEPA: Colab pilot

Run this in a **GPU runtime**, cell by cell. The first cell fetches the code from `https://github.com/kmylonas/3d-jepa`.
No source ZIP upload is needed. It records the exact Git commit; restarting the kernel reuses that checkout.
This notebook generates procedural objects, checks geometry, benchmarks the detected GPU, trains a smoke model,
then matched block-only and mixed-mask pilots. It has no geometry decoder and does not claim completion succeeds before evaluation.

Bulk generation/training can take substantial time depending on the actual runtime. No particular GPU or duration is assumed.
Checkpoints can be resumed with the same source/config/dataset. Drive saving is enabled below for models and results.
The dataset stays in temporary Colab storage and is regenerated after runtime loss.
''')
    code('''from google.colab import files
from pathlib import Path
import json, os, queue, shutil, subprocess, sys, threading, time, zipfile
'''+inspect.getsource(run_command)+'\n'+inspect.getsource(initialize_git_source)+'''
REPOSITORY = 'https://github.com/kmylonas/3d-jepa.git'
SOURCE_REF = 'main'  # Clone once; existing sessions retain their recorded commit.
WORK = initialize_git_source(Path('/content/3d-jepa'), REPOSITORY, SOURCE_REF)
os.chdir(WORK)
if str(WORK) not in sys.path: sys.path.insert(0, str(WORK))
run_command('pip', 'install', '-e', '.[dev]', log_dir=WORK / 'artifacts' / 'logs')
print('Source revision:', (WORK / 'source_git_revision.json').read_text())
''')
    markdown('''## Detect hardware and run CPU-sized correctness checks
The test suite uses small verification models. The actual pilot remains the agreed 16³ grid and 96-dimensional encoder.
''')
    code('''from object_grid_jepa.runtime import hardware_report
report = hardware_report()
print(json.dumps(report, indent=2))
if not report['cuda']:
    raise RuntimeError('Select Runtime → Change runtime type → GPU, then rerun.')
run_command('pytest', 'tests', '-q', log_dir=WORK / 'artifacts' / 'logs')
''')
    markdown('''## Save models/results to Drive; keep the dataset local
`USE_DRIVE=True` mounts your Drive for checkpoints, logs, figures, reports and small reproducibility metadata.
The full/partial point-cloud dataset always stays in the temporary runtime, even when Drive is enabled.
After runtime loss, regenerate it with the same source/config before resuming. Set `USE_DRIVE=False` to keep everything temporary.
''')
    code(inspect.getsource(configure_storage)+'''
USE_DRIVE = True
if USE_DRIVE:
    from google.colab import drive
    drive.mount('/content/drive')
drive_root = Path('/content/drive/MyDrive/object_grid_jepa_pilot') if USE_DRIVE else None
DATA, ARTIFACTS = configure_storage(WORK, drive_root)
if USE_DRIVE:
    (ARTIFACTS / 'logs').mkdir(parents=True, exist_ok=True)
    for path in (WORK / 'artifacts' / 'logs').glob('*.log'):
        shutil.copy2(path, ARTIFACTS / 'logs' / path.name)
RUNS = ARTIFACTS / 'runs'
PREVIEW = WORK / 'artifacts' / 'preview'
print('Temporary dataset:', DATA)
print('Checkpoints and results:', ARTIFACTS)
def command(module, *arguments):
    run_command(module, *arguments, log_dir=ARTIFACTS / 'logs')
''')
    markdown('''## Inspect three objects before bulk generation
Left: full sampled surface. Middle: one depth-derived partial view. Right: measured depth.
The visibility slice describes grid centers, not guaranteed whole-cell emptiness.
''')
    code('''from IPython.display import display, Image
command('object_grid_jepa.preview', '--output', PREVIEW)
display(Image(filename=str(PREVIEW / 'object_examples.png')))
display(Image(filename=str(PREVIEW / 'visibility_example.png')))
print((PREVIEW / 'preview_audit.json').read_text())
if USE_DRIVE:
    (ARTIFACTS / 'preview').mkdir(parents=True, exist_ok=True)
    for path in PREVIEW.iterdir():
        if path.suffix in {'.png', '.json'}:
            shutil.copy2(path, ARTIFACTS / 'preview' / path.name)
''')
    markdown('''## Generate/cache ProceduralObjects-v0
300 meshes split by geometry ID; 8,192 full points; calibrated 128² partial views.
Generation is resumable: completed files are reused only under the same manifest. Training objects also get held-out-view caches for the known-shape diagnostic.
This is **12,240 views rendered on CPU**, even in a GPU runtime; the GPU is used for model training.
Progress reports completed/reused views, the current object/view, elapsed time and a running ETA.
Every command streams output/errors and prints a 15-second heartbeat during quiet phases. Logs are saved under `ARTIFACTS/logs`.
`DATA/generation_progress.json` is also updated during generation. Interrupting the cell stops its child process;
rerunning reuses completed view files. Avoid resetting the runtime if you want to keep the temporary dataset cache.
''')
    code("""command('object_grid_jepa.data', '--output', DATA)
audit = json.loads((DATA / 'dataset_audit.json').read_text())
shutil.copy2(DATA / 'manifest.json', ARTIFACTS / 'dataset_manifest.json')
shutil.copy2(DATA / 'dataset_audit.json', ARTIFACTS / 'dataset_audit.json')
print({key: value for key, value in audit.items() if key != 'coverage_by_object'})
if not audit['complete'] or audit['views_below128_points']:
    raise RuntimeError('Incomplete/invalid view cache. Inspect the dataset audit before training.')
print('Objects with cell coverage below95%:', [x['shape_id'] for x in audit['coverage_by_object'] if x['fraction'] < .95])
""")
    markdown('''## Full-resolution 100-step smoke run
Twelve training shapes, six validation shapes; the same 16³ scientific model.
The trainer measures forward/backward CUDA memory and chooses microbatch with headroom, then accumulates to batch16.
It saves the device/precision/memory trials in `hardware.json`. It refuses to silently reduce grid/model resolution if microbatch1 cannot fit.
''')
    code('''smoke = RUNS / 'smoke'
arguments = ['--data', DATA, '--output', smoke, '--condition', 'mixed', '--steps', 100,
             '--validate-every', 100, '--smoke']
if (smoke / 'last.pt').exists(): arguments.append('--resume')
command('object_grid_jepa.train', *arguments)
print((smoke / 'hardware.json').read_text())
print((smoke / 'history.jsonl').read_text().splitlines()[-1])
''')
    markdown('''## Pilot A/B
A: block-only. B:50/50 block and camera examples. Same initial seed, model, optimizer-update budget and effective batch.
Inspect smoke loss, variance, and mask rejection first. Low loss alone is not success.
Console output is compact; full batch diagnostics remain in `history.jsonl` and `ARTIFACTS/logs`.
At validation, **block/baseline** and **camera/baseline** compare model error with a per-location mean-feature predictor:
below1 is better, above1 is worse. Watch the variance/eligibility guard too; a checkpoint can be eligible while worse than baseline.
These are the computationally expensive cells. Checkpoints are saved every250 updates; rerun to resume.
''')
    code('''for condition in ['block', 'mixed']:
    output = RUNS / condition
    arguments = ['--data', DATA, '--output', output, '--condition', condition, '--steps', 5000, '--seed', 0]
    if (output / 'last.pt').exists(): arguments.append('--resume')
    command('object_grid_jepa.train', *arguments)
''')
    markdown('''## Inspect curves and evaluate frozen predictions
Checkpoint selection uses fixed validation examples and a training-only coordinate-mean floor, with a collapse guard.
No eligible `best.pt` means the run is inconclusive; do not substitute an unqualified checkpoint and claim success.
Evaluation fits probes on training shapes, tunes on validation, and scores unseen shapes with object-clustered uncertainty.
It also reports shuffled-context/randomized-predictor controls and a distinct known-shape/new-view diagnostic.
''')
    code('''import matplotlib.pyplot as plt
figure, axes = plt.subplots(1, 3, figsize=(14, 3.5), layout='constrained')
for condition in ['block', 'mixed']:
    history = [json.loads(line) for line in (RUNS / condition / 'history.jsonl').read_text().splitlines()]
    axes[0].plot([x['step'] for x in history], [x['loss'] for x in history], label=condition)
    evaluated = [x for x in history if 'validation' in x]
    axes[1].plot([x['step'] for x in evaluated], [x['selection_score'] if x['selection_score'] is not None else float('nan') for x in evaluated], label=condition)
    axes[2].plot([x['step'] for x in evaluated], [x['validation']['variance'] for x in evaluated], label=condition)
for axis, title in zip(axes, ['Training loss', 'Validation ratio (lower is better)', 'Fixed-cell cross-object variance']):
    axis.set(title=title, xlabel='optimizer update'); axis.legend()
figure.savefig(ARTIFACTS / 'learning_curves.png', dpi=160)
display(figure); plt.close(figure)
for condition in ['block', 'mixed']:
    checkpoint = RUNS / condition / 'best.pt'
    if not checkpoint.exists():
        print(condition, ': no eligible checkpoint; inspect collapse/validation diagnostics.')
        continue
    command('object_grid_jepa.evaluate', '--data', DATA, '--checkpoint', checkpoint, '--output', RUNS / condition / 'evaluation')
    print((RUNS / condition / 'evaluation/results.md').read_text())
''')
    markdown('''## Download results to return to this chat
Includes checkpoints, histories, hardware/config manifests, figures and evaluation tables, but not the large dataset cache.
The ZIP is also saved alongside your Drive results when Drive is enabled.
Return this zip so we can inspect results and decide whether to repeat seeds1/2, revise masking, or train a separate decoder.
''')
    code(inspect.getsource(package_results)+'''
result_zip = package_results(WORK, DATA, ARTIFACTS)
print('Saved results archive:', ARTIFACTS / result_zip.name)
files.download(str(result_zip))
''')
    notebook=dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(display_name='Python3',language='python',name='python3'),
                  accelerator='GPU',colab=dict(name='object_grid_jepa_colab.ipynb')),cells=cells)
    for i,cell in enumerate(cells):cell['id']=f'pilot-{i:02d}'
    path.write_text(json.dumps(notebook,indent=1)+'\n');return path


def build_bundle(path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    files=[ROOT/'pyproject.toml']
    for directory in ['object_grid_jepa','tests','tools']:
        files.extend(sorted((ROOT/directory).glob('*.py')))
    files.extend(sorted((ROOT/'object_grid_jepa/decoding').glob('*.py')))
    files.extend(sorted((ROOT/'object_grid_jepa/student_readout').glob('*.py')))
    files.extend(sorted((ROOT/'object_grid_jepa/encoder_comparison').glob('*.py')))
    files.extend(sorted((ROOT/'object_grid_jepa/predictor_comparison').glob('*.py')))
    files.extend(p for p in [ROOT/'object_grid_jepa/predictor_comparison/README.md',
                 ROOT/'notebooks/object_grid_jepa_predictor_comparison_colab.ipynb',ROOT/'object_grid_jepa/encoder_comparison/README.md',
                 ROOT/'notebooks/object_grid_jepa_encoder_comparison_colab.ipynb',ROOT/'object_grid_jepa/student_readout/README.md',
                 ROOT/'notebooks/object_grid_jepa_student_readout_colab.ipynb',ROOT/'object_grid_jepa/decoding/README.md',
                 ROOT/'notebooks/object_grid_jepa_decoder_colab.ipynb',ROOT/'object_grid_jepa/README.md',ROOT/'notebooks/object_grid_jepa_colab.ipynb',
                 ROOT/'docs/superpowers/specs/2026-11-26-object-grid-jepa-pilot-design.md'] if p.exists())
    manifest=dict(files={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED) as archive:
        for source in files:archive.write(source,source.relative_to(ROOT))
        archive.writestr('bundle-manifest.json',json.dumps(manifest,sort_keys=True))
    path.with_suffix('.sha256').write_text(hashlib.sha256(path.read_bytes()).hexdigest()+'\n')
    return path


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,default=ROOT/'dist')
    args=parser.parse_args();print(build_notebook(ROOT/'notebooks/object_grid_jepa_colab.ipynb'))
    print(build_bundle(args.output/'object_grid_jepa_source.zip'))
