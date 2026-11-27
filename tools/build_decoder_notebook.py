"""Build the separate frozen-JEPA local geometry decoder Colab notebook."""
import inspect
import json
from pathlib import Path
import zipfile

from tools.package_object_jepa import initialize_git_source, run_command

ROOT=Path(__file__).resolve().parents[1]


def package_decoder_results(output,destination):
    """Export experiment outputs; never raw clouds, feature caches or input ZIPs."""
    output,destination=Path(output),Path(destination)
    allowed={'.pt','.json','.jsonl','.md','.png','.ply','.log'}
    with zipfile.ZipFile(destination,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for path in sorted(output.rglob('*')):
            relative=path.relative_to(output)
            if (path.is_file() and path.suffix in allowed and
                not {'data','cache','inputs','jepa_source'}.intersection(relative.parts)):
                z.write(path,relative)
    return destination


def build_notebook(path):
    cells=[]
    def md(text):cells.append(dict(cell_type='markdown',metadata={},source=text.splitlines(keepends=True)))
    def code(text):cells.append(dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=text.splitlines(keepends=True)))
    md('''# Inspect geometry in frozen JEPA cell features

This separate experiment **keeps the existing mixed JEPA frozen**. Train a shared local occupancy MLP on its
full-cloud teacher features, then apply that exact decoder to features predicted from a single camera partial.
Each geometry query reads only its cell latent and position. The teacher surface is a privileged reference.

Run all cells in a **GPU runtime**. The existing dataset/results ZIPs are restored, so no dataset regeneration
or original JEPA training is needed. Feature/label caches remain in temporary runtime storage;
decoder weights, logs, meshes and figures are saved to Drive. Edit the two archive paths below if needed.
No GPU model, memory size or completion time is assumed. Commands stream logs with quiet-period heartbeats.
''')
    code('''from pathlib import Path
import json, os, queue, shutil, subprocess, sys, threading, time, zipfile
from google.colab import files
'''+inspect.getsource(run_command)+'\n'+inspect.getsource(initialize_git_source)+'''
REPOSITORY = 'https://github.com/kmylonas/3d-jepa.git'
SOURCE_REF = 'main'
WORK = initialize_git_source(Path('/content/3d-jepa-decoder'), REPOSITORY, SOURCE_REF)
os.chdir(WORK)
if str(WORK) not in sys.path: sys.path.insert(0, str(WORK))
run_command('pip', 'install', '-e', '.[dev,decoder]', log_dir=WORK/'artifacts'/'setup_logs')
# A reused kernel may still hold modules imported by the older pilot notebook.
for name in list(sys.modules):
    if name == 'object_grid_jepa' or name.startswith('object_grid_jepa.'):
        del sys.modules[name]
''')
    md('''## Hardware and CPU-sized correctness checks
The scientific JEPA configuration is preserved. Frozen extraction uses detected CUDA precision;
the small decoder trains in float32. Querying is chunked to bound memory. If GPU extraction exhausts memory,
stop and select a larger runtime; the code does not silently change the scientific grid/model.
''')
    code('''from object_grid_jepa.runtime import hardware_report
report = hardware_report()
print(json.dumps(report, indent=2))
if not report['cuda']:
    raise RuntimeError('Select Runtime → Change runtime type → GPU, then rerun.')
run_command('pytest', 'tests', '-q', log_dir=WORK/'artifacts'/'setup_logs')
''')
    md('''## Mount Drive and choose the existing archives
Upload your already downloaded dataset ZIP to Drive once. The defaults below are suggestions;
change them to where **your** archives live. The results ZIP must contain `runs/mixed/best.pt`.
The original dataset and pilot outputs are read only. This experiment writes to a separate output folder.
Keep that folder with the same Git source and configuration when resuming.
''')
    code('''from google.colab import drive
drive.mount('/content/drive')
DATASET_ZIP = Path('/content/drive/MyDrive/3d_jepa_datasets/object_grid_jepa_dataset.zip')
JEPA_RESULTS_ZIP = Path('/content/drive/MyDrive/object_grid_jepa_pilot/object_grid_jepa_results.zip')
ARTIFACTS = Path('/content/drive/MyDrive/object_grid_jepa_decoder')
LOCAL = WORK/'artifacts'/'decoder_local'
ARTIFACTS.mkdir(parents=True, exist_ok=True)
LOCAL.mkdir(parents=True, exist_ok=True)
for path in [DATASET_ZIP, JEPA_RESULTS_ZIP]:
    if not path.is_file():
        raise FileNotFoundError(f'Archive not found: {path}. Edit the path above to its actual Drive location.')
from object_grid_jepa.decoding.io import copy_archive, persist_provenance
persist_provenance(json.loads((WORK/'source_git_revision.json').read_text()), ARTIFACTS/'source_git_revision.json')
(ARTIFACTS/'logs').mkdir(exist_ok=True)
for path in (WORK/'artifacts'/'setup_logs').glob('*.log'):
    shutil.copy2(path, ARTIFACTS/'logs'/path.name)
def command(module, *arguments):
    run_command(module, *arguments, log_dir=ARTIFACTS/'logs')
print('Temporary dataset/features:', LOCAL)
print('Persistent experiment outputs:', ARTIFACTS)
''')
    md('''## Restore the archived dataset and selected mixed checkpoint
Copy archives to the runtime first, then extract locally. The archived manifest and geometry-ID split
are preserved exactly. ZIP checksums, checkpoint identity and dataset hash are recorded.
Extraction checks paths/CRC and reuses identical completed files. It never generates new views.
''')
    code('''INPUTS = LOCAL/'inputs'
INPUTS.mkdir(exist_ok=True)
for source, name in [(DATASET_ZIP, 'dataset.zip'), (JEPA_RESULTS_ZIP, 'pilot_results.zip')]:
    target = INPUTS/name
    copy_archive(source, target)
command('object_grid_jepa.decoding.io', '--dataset-zip', INPUTS/'dataset.zip',
        '--results-zip', INPUTS/'pilot_results.zip', '--work', LOCAL)
DATA = LOCAL/'data'
JEPA_CHECKPOINT = LOCAL/'jepa_source'/'runs/mixed/best.pt'
CACHE = LOCAL/'cache'
for source, name in [(DATA/'manifest.json', 'dataset_manifest.json'),
                     (DATA/'dataset_audit.json', 'dataset_audit.json'),
                     (LOCAL/'input_archives.json', 'input_archives.json')]:
    persist_provenance(json.loads(source.read_text()), ARTIFACTS/name)
print((LOCAL/'input_archives.json').read_text())
''')
    md('''## Cache frozen teacher features and geometry supervision
One frozen full-cloud pass per object. Store cell features plus continuous query coordinates and inside/outside
labels locally. The label is membership in the actual enclosed solid, including its interior.
Half the training queries cover the workspace; half are near the surface. These labels are training/scoring data,
never predictor inputs. Progress prints one line per object; valid cache entries resume automatically.
''')
    code('''command('object_grid_jepa.decoding.cache', '--data', DATA, '--checkpoint', JEPA_CHECKPOINT, '--output', CACHE)
persist_provenance(json.loads((CACHE/'manifest.json').read_text()), ARTIFACTS/'feature_cache_manifest.json')
persist_provenance({'content_hash': json.loads((CACHE/'ready.json').read_text())['content_hash']}, ARTIFACTS/'feature_cache_content.json')
print((CACHE/'ready.json').read_text())
''')
    md('''## Check decoder training first
A separate 100-update check uses the same decoder and frozen features. It verifies the GPU training/save path;
its weights are **not** used to initialize or select the main experiment.
''')
    code('''smoke = ARTIFACTS/'smoke_decoder'
arguments = ['--cache', CACHE, '--output', smoke, '--steps', 100]
if (smoke/'last.pt').exists(): arguments.append('--resume')
command('object_grid_jepa.decoding.train', *arguments)
''')
    md('''## Train the local decoder
3,000 optimizer updates; four training objects and 1,024 queries per object per update.
Only the MLP parameters change. Validation BCE on fixed held-out objects selects `best.pt` every100 updates;
`last.pt` also stores optimizer/RNG state. Rerunning this cell resumes the same run.
After a runtime reset, rerun earlier cells to restore the same inputs and rebuild the temporary feature cache.
Resume verifies feature contents and precision. A different GPU/precision may require a new decoder output folder;
existing provenance is preserved. Keep SOURCE_REF at the recorded commit when restarting an existing experiment.
''')
    code('''RUN = ARTIFACTS/'decoder'
arguments = ['--cache', CACHE, '--output', RUN, '--steps', 3000]
if (RUN/'last.pt').exists(): arguments.append('--resume')
command('object_grid_jepa.decoding.train', *arguments)
''')
    md('''## Inspect train and validation curves
BCE measures inside/outside prediction. Low validation BCE alone does not establish completion;
next inspect geometry and the controls. Train/validation use the same fixed query sampling scheme.
''')
    code('''import matplotlib.pyplot as plt
from IPython.display import display, Image, Markdown
history = [json.loads(line) for line in (RUN/'history.jsonl').read_text().splitlines()]
validated = [row for row in history if 'validation' in row]
figure, axis = plt.subplots(figsize=(8, 3.5), layout='constrained')
axis.plot([r['step'] for r in history], [r['loss'] for r in history], label='train BCE')
axis.plot([r['step'] for r in validated], [r['validation']['bce'] for r in validated], label='validation BCE')
axis.set(xlabel='optimizer update', ylabel='BCE'); axis.legend()
figure.savefig(ARTIFACTS/'decoder_learning_curves.png', dpi=150)
display(figure); plt.close(figure)
''')
    md('''## Reconstruct and evaluate unseen geometry
All45 test objects, four predetermined camera views each. Query a fixed dense lattice and extract the0.5 surface.
Compare teacher, predicted, training-mean, wrong-object and same-family wrong-object features using the **same decoder**.
The actual prediction path receives only partial XYZ. Ground truth is used afterwards for scoring and display.

Full and strictly behind-depth IoU are reported separately. Surface errors use millimetres. Hidden completeness
checks the occluded true surface. Empty reconstructions are explicit penalized failures. Uncertainty clusters by object.
One completed object/view group is saved at a time; rerunning reuses finished groups with the same protocol.
For a later24-view assessment, use a new output directory and `--views24`.
''')
    code('''EVALUATION = ARTIFACTS/'evaluation_4views'
command('object_grid_jepa.decoding.evaluate', '--data', DATA, '--checkpoint', JEPA_CHECKPOINT,
        '--cache', CACHE, '--decoder-checkpoint', RUN/'best.pt', '--output', EVALUATION, '--views', 4)
display(Markdown((EVALUATION/'results.md').read_text()))
''')
    md('''## See original, partial input and reconstructed surfaces
Two test objects per family are chosen by ID before decoding. The six panels share coordinates and scale:
full truth, partial camera input, teacher reference, prediction from the back, overlay, and surface-error heatmap.
Gold overlay points mark genuinely occluded ground truth. The reverse viewpoint exposes the hidden back.
''')
    code('''for path in sorted((EVALUATION/'figures').glob('*.png')):
    print(path.name)
    display(Image(filename=str(path)))
''')
    md('''## Download decoder results
The archive includes weights/resume state, configuration, logs, metric reports, meshes and figures.
It excludes dataset/feature caches and the input ZIPs. Return it to this chat for interpretation.
''')
    code(inspect.getsource(package_decoder_results)+'''
result_zip = package_decoder_results(ARTIFACTS, WORK/'object_grid_jepa_decoder_results.zip')
shutil.copy2(result_zip, ARTIFACTS/result_zip.name)
print('Saved:', ARTIFACTS/result_zip.name)
files.download(str(result_zip))
''')
    md('''## Optional final disconnect
Enable before Run all if you want automatic disconnection after successful completion. If a previous cell fails,
Colab may stop the queue and never execute this cell. Save/inspect the error and disconnect manually in that case.
All model/results files above are already on Drive; temporary dataset/features are disposable.
''')
    code('''DISCONNECT_WHEN_DONE = False
if DISCONNECT_WHEN_DONE:
    from google.colab import runtime
    drive.flush_and_unmount()
    runtime.unassign()
''')
    for i,cell in enumerate(cells):cell['id']=f'decoder-{i:02d}'
    notebook=dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(display_name='Python3',language='python',name='python3'),
                  accelerator='GPU',colab=dict(name='object_grid_jepa_decoder_colab.ipynb')),cells=cells)
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(notebook,indent=1)+'\n')
    return path


if __name__=='__main__':print(build_notebook(ROOT/'notebooks/object_grid_jepa_decoder_colab.ipynb'))
