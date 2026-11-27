"""Build the frozen final-student encoder full-to-partial geometry experiment."""
import inspect
import json
from pathlib import Path

from tools.package_object_jepa import initialize_git_source,run_command
from tools.build_decoder_notebook import package_decoder_results

ROOT=Path(__file__).resolve().parents[1]



def checkout_ref(work,requested):
    """Keep an existing checkout's recorded alias when pinning its same commit."""
    path=Path(work)/'source_git_revision.json'
    if path.exists():
        record=json.loads(path.read_text())
        if requested==record.get('commit'):return record.get('requested_ref') or requested
    return requested


def build_notebook(path):
    cells=[]
    def md(s):cells.append(dict(cell_type='markdown',metadata={},source=s.splitlines(keepends=True)))
    def code(s):cells.append(dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=s.splitlines(keepends=True)))
    md('''# Final student encoder: full-cloud training, full + partial evaluation

**Training:** full object cloud → frozen final student encoder → train a new local geometry decoder.
**Evaluation A:** full cloud → that student encoder → same decoder → reconstructed surface.
**Evaluation B:** one-camera partial cloud → that student encoder → same decoder → reconstructed surface.

Neither EMA teacher features nor the JEPA predictor are used. All JEPA weights stay frozen.
Both encoder inputs retain all fixed grid positions: cells without sampled points have zero point content
plus their position, then receive contextual features from the student Transformer. This dense-grid diagnostic
differs from the original observed-token camera context; the partial test includes full-to-partial distribution shift.

Reuse the existing dataset and original pilot results ZIPs. The final student comes from `runs/mixed/last.pt`.
Only train the new decoder. Use a GPU runtime; expensive work stays in Colab. Checkpoints, meshes, figures,
reports and live logs save to Drive; dataset/feature caches stay temporary. Existing decoder outputs are preserved.
''')
    code('''from pathlib import Path
import json, os, queue, shutil, subprocess, sys, threading, time, zipfile
from google.colab import files
'''+inspect.getsource(run_command)+'\n'+inspect.getsource(initialize_git_source)+'\n'+inspect.getsource(checkout_ref)+'''
REPOSITORY = 'https://github.com/kmylonas/3d-jepa.git'
SOURCE_REF = 'main'
WORK_ROOT = Path('/content/3d-jepa-student-readout')
WORK = initialize_git_source(WORK_ROOT, REPOSITORY, checkout_ref(WORK_ROOT, SOURCE_REF))
os.chdir(WORK)
if str(WORK) not in sys.path: sys.path.insert(0, str(WORK))
run_command('pip', 'install', '-e', '.[dev,decoder]', log_dir=WORK/'artifacts'/'setup_logs')
for name in list(sys.modules):
    if name == 'object_grid_jepa' or name.startswith('object_grid_jepa.'):
        del sys.modules[name]
''')
    md('''## Detect this runtime and check correctness
No GPU model or memory size is assumed. Frozen extraction uses native supported precision;
the local decoder trains in float32. Single-object extraction and chunked queries bound memory.
The scientific grid/model are retained. If extraction cannot fit, stop and choose a larger GPU runtime.
''')
    code('''from object_grid_jepa.runtime import hardware_report
report = hardware_report()
print(json.dumps(report, indent=2))
if not report['cuda']:
    raise RuntimeError('Select Runtime → Change runtime type → GPU, then rerun.')
run_command('pytest', 'tests', '-q', log_dir=WORK/'artifacts'/'setup_logs')
''')
    md('''## Drive inputs and separate student experiment output
Edit archive paths to their actual locations. The dataset ZIP is the one you already uploaded;
the pilot results ZIP must contain final `runs/mixed/last.pt`. No source ZIP or dataset regeneration is needed.
Source/input provenance is preserved. To resume an existing experiment, use its recorded source commit in SOURCE_REF
and the same feature extraction runtime/precision; changed feature contents require a new output folder.
''')
    code('''from google.colab import drive
drive.mount('/content/drive')
DATASET_ZIP = Path('/content/drive/MyDrive/3d_jepa_datasets/object_grid_jepa_dataset.zip')
JEPA_RESULTS_ZIP = Path('/content/drive/MyDrive/object_grid_jepa_pilot/object_grid_jepa_results.zip')
ARTIFACTS = Path('/content/drive/MyDrive/object_grid_jepa_student_readout')
LOCAL = WORK/'artifacts'/'student_readout_local'
ARTIFACTS.mkdir(parents=True, exist_ok=True)
LOCAL.mkdir(parents=True, exist_ok=True)
for path in [DATASET_ZIP, JEPA_RESULTS_ZIP]:
    if not path.is_file():
        raise FileNotFoundError(f'Archive missing: {path}. Set its actual Drive path above; no regeneration is necessary.')
from object_grid_jepa.decoding.io import copy_archive, persist_provenance
from object_grid_jepa.student_readout.common import persist_source_revision
persist_source_revision(json.loads((WORK/'source_git_revision.json').read_text()), ARTIFACTS/'source_git_revision.json')
(ARTIFACTS/'logs').mkdir(exist_ok=True)
for path in (WORK/'artifacts'/'setup_logs').glob('*.log'):
    shutil.copy2(path, ARTIFACTS/'logs'/path.name)
def command(module, *arguments):
    run_command(module, *arguments, log_dir=ARTIFACTS/'logs')
print('Temporary data/features:', LOCAL)
print('Persistent student experiment:', ARTIFACTS)
''')
    md('''## Restore the original dataset and final mixed checkpoint
SHA256 and archive membership checks prevent stale files being substituted.
The archived manifest/splits are reused exactly, including differences from newer NumPy sampling implementations.
The loader freezes the student and verifies the original JEPA source/checkpoint identity.
''')
    code('''INPUTS = LOCAL/'inputs'
INPUTS.mkdir(exist_ok=True)
for source, name in [(DATASET_ZIP, 'dataset.zip'), (JEPA_RESULTS_ZIP, 'pilot_results.zip')]:
    print('Checking archive:', source, flush=True)
    copy_archive(source, INPUTS/name)
command('object_grid_jepa.student_readout.common', '--dataset-zip', INPUTS/'dataset.zip',
        '--results-zip', INPUTS/'pilot_results.zip', '--work', LOCAL)
DATA = LOCAL/'data'
JEPA_CHECKPOINT = LOCAL/'jepa_source'/'runs/mixed/last.pt'
CACHE = LOCAL/'student_cache'
for source, name in [(DATA/'manifest.json', 'dataset_manifest.json'),
                     (DATA/'dataset_audit.json', 'dataset_audit.json'),
                     (LOCAL/'input_archives.json', 'input_archives.json')]:
    persist_provenance(json.loads(source.read_text()), ARTIFACTS/name)
print((LOCAL/'input_archives.json').read_text())
''')
    md('''## Cache full-cloud student features and geometry labels
The student receives complete surface clouds for decoder training. Each cell latent is normalized as in the prior
readout, and each local decoder query receives only that cell feature plus query position. No global pooling.
Inside/outside labels describe the enclosed solid, not the existence of sampled surface points.
Half the queries are uniform workspace and half are near the surface. Valid entries resume automatically.
''')
    code('''command('object_grid_jepa.student_readout.cache', '--data', DATA, '--checkpoint', JEPA_CHECKPOINT, '--output', CACHE)
persist_provenance(json.loads((CACHE/'manifest.json').read_text()), ARTIFACTS/'feature_cache_manifest.json')
persist_provenance({'content_hash': json.loads((CACHE/'ready.json').read_text())['content_hash']}, ARTIFACTS/'feature_cache_content.json')
print((CACHE/'ready.json').read_text()[:1000])
''')
    md('''## Separate 100-update smoke check
Same feature source/decoder, separate output. These weights are not used to initialize or select the main experiment.
''')
    code('''smoke = ARTIFACTS/'smoke_decoder'
arguments = ['--cache', CACHE, '--output', smoke, '--steps', 100]
if (smoke/'last.pt').exists(): arguments.append('--resume')
command('object_grid_jepa.student_readout.train', *arguments)
''')
    md('''## Train only the new local geometry decoder
3,000 updates, four training objects x1,024 queries per update, three128-unit hidden layers.
Full-cloud student features only; no partial training. Fixed full-cloud validation BCE selects best.pt every100 updates.
last.pt also saves optimizer/RNG state for resume. Encoder weights do not change.
''')
    code('''RUN = ARTIFACTS/'decoder'
arguments = ['--cache', CACHE, '--output', RUN, '--steps', 3000]
if (RUN/'last.pt').exists(): arguments.append('--resume')
command('object_grid_jepa.student_readout.train', *arguments)
''')
    md('''## Decoder learning curves
Both curves assess full-cloud student-feature readout. Partial-cloud performance is assessed separately below.
''')
    code('''import matplotlib.pyplot as plt
from IPython.display import display, Image, Markdown
history = [json.loads(line) for line in (RUN/'history.jsonl').read_text().splitlines()]
validated = [r for r in history if 'validation' in r]
fig, axis = plt.subplots(figsize=(8, 3.5), layout='constrained')
axis.plot([r['step'] for r in history], [r['loss'] for r in history], label='train: full-cloud student')
axis.plot([r['step'] for r in validated], [r['validation']['bce'] for r in validated], label='validation: full-cloud student')
axis.set(xlabel='decoder optimizer update', ylabel='occupancy BCE'); axis.legend()
fig.savefig(ARTIFACTS/'learning_curves.png', dpi=150)
display(fig); plt.close(fig)
''')
    md('''## Evaluate full clouds and camera partials using the same decoder
All45 held-out shapes x four predeclared views. Fixed query locations; no hidden-surface coordinates are provided
to the encoder or decoder. Full-cloud student features use their cache; partial student features are computed
from camera-visible XYZ only, keeping position tokens for every grid cell. No JEPA predictor is called.

Training-only mean-feature and wrong-object controls provide context for the results. Full/hidden IoU and surface
errors report object-level uncertainty and explicit failures. The Markdown table includes per-metric valid cases.
Reruns reuse completed groups only when promised meshes/figures are present. For optional24 views, choose a fresh
assessment folder and --views24. Metrics did not select the decoder checkpoint.
''')
    code('''EVALUATION = ARTIFACTS/'evaluation_4views'
command('object_grid_jepa.student_readout.evaluate', '--data', DATA, '--checkpoint', JEPA_CHECKPOINT,
        '--cache', CACHE, '--decoder-checkpoint', RUN/'best.pt', '--output', EVALUATION, '--views', 4)
display(Markdown((EVALUATION/'results.md').read_text()))
''')
    md('''## Inspect front and back reconstructions and clearer overlays
Each fixed example has **two figures**, one for full input and one for camera-partial input.
Panels: input cloud, front reconstruction, front overlay; ground-truth back, back reconstruction, back overlay.
The back view rotates the same reconstructed surface; no extra camera information is supplied.
Blue ground-truth feature edges remain visible through sparse translucent orange reconstruction samples.
Both conditions share physical axes/display bounds. Solid reconstruction panels remain available alongside overlays.
''')
    code('''for path in sorted((EVALUATION/'figures').glob('*.png')):
    print(path.name)
    display(Image(filename=str(path)))
''')
    md('''## Export results
Contains decoder weights/resume state, configurations, logs, reports, both reconstructed meshes and front/back figures.
Dataset, feature caches and input ZIPs are excluded. Return the notebook with outputs or this ZIP for assessment.
''')
    code(inspect.getsource(package_decoder_results)+'''
result_zip = package_decoder_results(ARTIFACTS, WORK/'object_grid_jepa_student_readout_results.zip')
shutil.copy2(result_zip, ARTIFACTS/result_zip.name)
print('Saved:', ARTIFACTS/result_zip.name)
files.download(str(result_zip))
''')
    md('''## Optional final disconnect
Enable before Run all to disconnect after successful completion. If a previous cell fails, Colab may stop
before this final cell; save/inspect the error and disconnect manually then.
''')
    code('''DISCONNECT_WHEN_DONE = False
if DISCONNECT_WHEN_DONE:
    from google.colab import runtime
    drive.flush_and_unmount()
    runtime.unassign()
''')
    for i,cell in enumerate(cells):cell['id']=f'student-readout-{i:02d}'
    value=dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(display_name='Python3',language='python',name='python3'),
               accelerator='GPU',colab=dict(name='object_grid_jepa_student_readout_colab.ipynb')),cells=cells)
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value,indent=1)+'\n');return path


if __name__=='__main__':print(build_notebook(ROOT/'notebooks/object_grid_jepa_student_readout_colab.ipynb'))
