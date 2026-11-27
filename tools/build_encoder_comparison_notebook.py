"""Build matched trained-versus-random frozen encoder readout Colab."""
import inspect
import json
from pathlib import Path
import tempfile

from tools.build_student_readout_notebook import build_notebook as build_student_notebook
from tools.build_decoder_notebook import package_decoder_results

ROOT=Path(__file__).resolve().parents[1]


def build_notebook(path):
    # Reuse the tested bootstrap, GPU check, Drive provenance and archive restore.
    with tempfile.TemporaryDirectory() as directory:
        template=json.loads(build_student_notebook(Path(directory)/'template.ipynb').read_text())
    cells=template['cells'][:8]
    if cells[7]['cell_type']!='code' or "'runs/mixed/last.pt'" not in ''.join(cells[7]['source']):
        raise RuntimeError('Student bootstrap template changed; review comparison setup before building')
    def replace_source(index,text):cells[index]['source']=text.splitlines(keepends=True)
    replace_source(0,'''# What does JEPA pretraining add to geometry readout?

Compare **JEPA-trained versus randomly initialized frozen encoders** with the same architecture.
The random encoder reproduces the original JEPA initialization seed; it receives no pretrained weights.
**Both decoders are trained**, separately on their own encoder's full-cloud features, from identical initial
weights and using the exact same objects, query coordinates, labels, budget and validation-selection rule.

Evaluate both heads with full and camera-partial clouds. Every grid position is included; no-sample cells
start with zero point content plus position. No EMA teacher features or JEPA predictor are used.
This is the same dense-grid full-to-partial diagnostic as the previous student experiment.

This notebook refits **both heads together** so runtime and fitting conditions are matched. It does not
retrain JEPA or regenerate the dataset. Use your existing dataset and original pilot-results ZIPs.
Features/data remain temporary. New weights, figures, metrics and logs save to a separate Drive folder.
The initial pilot uses one matched encoder/head seed; object-bootstrap intervals do not cover seed variability.
''')
    replace_source(1,''.join(cells[1]['source']).replace("Path('/content/3d-jepa-student-readout')","Path('/content/3d-jepa-encoder-comparison')"))
    replace_source(4,'''## Mount Drive: existing archives, new comparison output
Edit the two archive paths if necessary. Keep the original results ZIP with mixed/best.pt and mixed/last.pt;
only final last.pt student weights enter the trained arm. Old experiment folders are preserved.
To resume after a reset, use the recorded source commit and matching numerical runtime/feature cache.
''')
    replace_source(5,''.join(cells[5]['source']).replace('MyDrive/object_grid_jepa_student_readout','MyDrive/object_grid_jepa_encoder_comparison')
                   .replace("'student_readout_local'","'encoder_comparison_local'").replace('Persistent student experiment:','Persistent matched comparison:'))
    replace_source(6,'''## Restore the existing dataset and final JEPA checkpoint
The shared restorer preserves the archived manifest/splits and verifies ZIP membership/checksums.
No dataset generation. The comparison loader checks final-run completion, source compatibility and encoder fingerprints.
''')
    replace_source(7,''.join(cells[7]['source']).replace("'student_cache'","'comparison_cache'"))
    def md(s):cells.append(dict(cell_type='markdown',metadata={},source=s.splitlines(keepends=True)))
    def code(s):cells.append(dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=s.splitlines(keepends=True)))
    md('''## Cache paired frozen features with one shared set of targets
The JEPA arm loads the final student. The random arm constructs the same encoder from the original initialization
seed, with no trained parameters copied. Both remain frozen. Full-cloud features are normalized identically.
Queries and solid-occupancy labels are written **once per object** and shared exactly by both heads.
Progress streams per object, with quiet-period heartbeats and persistent command logs.
''')
    code('''command('object_grid_jepa.encoder_comparison.cache', '--data', DATA, '--checkpoint', JEPA_CHECKPOINT, '--output', CACHE)
metadata = json.loads((CACHE/'manifest.json').read_text())
ready = json.loads((CACHE/'ready.json').read_text())
persist_provenance(metadata, ARTIFACTS/'feature_cache_manifest.json')
persist_provenance({k: ready[k] for k in ['content_hash', 'supervision_hash', 'random_encoder_file_sha256']}, ARTIFACTS/'feature_cache_content.json')
print({k: metadata[k] for k in ['encoder_seed', 'encoder_pretrained', 'encoder_hashes', 'checkpoint_step', 'shared_supervision']})
''')
    md('''## Separate 100-update smoke check for both heads
Same scientific feature/decoder sizes, separate outputs. Main runs start fresh and do not use these smoke weights.
Each arm resumes its own existing checkpoint automatically.
''')
    code('''command('object_grid_jepa.encoder_comparison.train', '--cache', CACHE, '--output', ARTIFACTS/'smoke_runs', '--steps', 100)
''')
    md('''## Fit the matched decoder heads
Each head trains for3,000 updates, four objects x1,024 queries/update. Both start from identical decoder weights
and see identical object/query index sequences and labels. Only the features differ.
Full-cloud validation every100 updates selects each head's own best checkpoint; held-out test metrics do not select it.
Neither encoder is updated. Resume preserves optimizer/RNG state separately for each arm.
''')
    code('''RUNS = ARTIFACTS/'runs'
command('object_grid_jepa.encoder_comparison.train', '--cache', CACHE, '--output', RUNS, '--steps', 3000)
identities = {arm: json.loads((RUNS/arm/'run.json').read_text()) for arm in ['jepa', 'random']}
assert identities['jepa']['initial_decoder_hash'] == identities['random']['initial_decoder_hash']
assert identities['jepa']['supervision_hash'] == identities['random']['supervision_hash']
print('Matched initialization:', identities['jepa']['initial_decoder_hash'])
print((RUNS/'matched_training.json').read_text())
''')
    md('''## Compare full-cloud decoder learning curves
Different losses are meaningful only under the matched data and initialization above. The validation curve measures
full-cloud feature readout; hidden-region completion is assessed separately below.
''')
    code('''import matplotlib.pyplot as plt
from IPython.display import display, Image, Markdown
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), layout='constrained')
for arm in ['jepa', 'random']:
    history = [json.loads(line) for line in (RUNS/arm/'history.jsonl').read_text().splitlines()]
    val = [r for r in history if 'validation' in r]
    axes[0].plot([r['step'] for r in history], [r['loss'] for r in history], label=arm)
    axes[1].plot([r['step'] for r in val], [r['validation']['bce'] for r in val], label=arm)
for axis, title in zip(axes, ['Full-cloud train BCE', 'Full-cloud validation BCE']):
    axis.set(title=title, xlabel='decoder update', ylabel='BCE'); axis.legend()
fig.savefig(ARTIFACTS/'matched_learning_curves.png', dpi=150)
display(fig); plt.close(fig)
''')
    md('''## Paired full and partial geometry assessment
All45 held-out objects and four fixed camera views; same query lattice, true surface samples, visible cloud and
camera-hidden scoring regions for both arms. Both decoder runs must finish before assessment.
Runtime/precision is matched to the cache. Empty/degenerate fields incur explicit surface-error penalties.

The report shows each arm and **paired JEPA gains**. Positive gain favors pretraining: JEPA-minus-random for
IoU/F-score; random-minus-JEPA for distance errors. Confidence intervals resample geometry IDs with matched
views, not independent screenshots. Undefined-pair counts are explicit. This is a one-initialization pilot.
Reruns verify saved mesh/figure checksums before reusing completed cases.
''')
    code('''EVALUATION = ARTIFACTS/'evaluation_4views'
command('object_grid_jepa.encoder_comparison.evaluate', '--data', DATA, '--checkpoint', JEPA_CHECKPOINT,
        '--cache', CACHE, '--runs', RUNS, '--output', EVALUATION, '--views', 4)
display(Markdown((EVALUATION/'results.md').read_text()))
''')
    md('''## Inspect matched front/back reconstructions
Two fixed test IDs per family, separate full-input and partial-input figures.
Columns: ground truth, JEPA encoder + fitted decoder, random encoder + fitted decoder.
Rows: front and back views of the same mesh. Physical scales match across arms and input modes.
Random refers to the frozen encoder only; both geometry decoders have been trained.
''')
    code('''for path in sorted((EVALUATION/'figures').glob('*.png')):
    print(path.name)
    display(Image(filename=str(path)))
''')
    md('''## Export the comparison
Includes both fitted heads and resume state, random encoder weights/seed, matched-training identities, metrics,
paired gains, meshes, figures and logs. Excludes dataset/feature caches and input ZIPs.
Return this notebook with outputs or the results ZIP to compare the geometry retained after JEPA training.
''')
    code(inspect.getsource(package_decoder_results)+'''
result_zip = package_decoder_results(ARTIFACTS, WORK/'object_grid_jepa_encoder_comparison_results.zip')
shutil.copy2(result_zip, ARTIFACTS/result_zip.name)
print('Saved:', ARTIFACTS/result_zip.name)
files.download(str(result_zip))
''')
    md('''## Optional disconnect after successful completion
If a previous cell fails, Colab may stop before this cell; inspect the error and disconnect manually then.
''')
    code('''DISCONNECT_WHEN_DONE = False
if DISCONNECT_WHEN_DONE:
    from google.colab import runtime
    drive.flush_and_unmount()
    runtime.unassign()
''')
    for i,cell in enumerate(cells):cell['id']=f'encoder-comparison-{i:02d}'
    template['cells']=cells;template['metadata']['colab']['name']='object_grid_jepa_encoder_comparison_colab.ipynb'
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(template,indent=1)+'\n');return path


if __name__=='__main__':print(build_notebook(ROOT/'notebooks/object_grid_jepa_encoder_comparison_colab.ipynb'))
