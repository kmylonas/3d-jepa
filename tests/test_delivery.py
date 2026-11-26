import ast
import json
from pathlib import Path
import subprocess
import zipfile
import pytest

from tools.package_object_jepa import build_bundle,build_notebook,safe_extract,initialize_source
from tools import package_object_jepa


def test_bundle_is_self_contained_and_notebook_code_parses(tmp_path):
    notebook=build_notebook(tmp_path/'pilot.ipynb')
    document=json.loads(notebook.read_text())
    assert document['nbformat']==4
    for cell in document['cells']:
        if cell['cell_type']=='code':ast.parse(''.join(cell['source']))
    archive=build_bundle(tmp_path/'source.zip')
    safe_extract(archive,tmp_path/'unpacked')
    assert (tmp_path/'unpacked'/'object_grid_jepa'/'train.py').is_file()
    assert (tmp_path/'unpacked'/'object_grid_jepa'/'evaluate.py').is_file()
    assert (tmp_path/'unpacked'/'pyproject.toml').is_file()


def test_upload_extraction_rejects_paths_outside_workspace(tmp_path):
    bad=tmp_path/'bad.zip'
    with zipfile.ZipFile(bad,'w') as z:z.writestr('../escaped.py','bad')
    with pytest.raises(ValueError,match='path'):
        safe_extract(bad,tmp_path/'destination')
    assert not (tmp_path/'escaped.py').exists()


def test_kernel_restart_reuses_verified_source_without_reupload(tmp_path):
    archive=build_bundle(tmp_path/'source.zip');destination=tmp_path/'work'
    safe_extract(archive,destination)
    def upload():raise AssertionError('Existing verified source should not prompt another upload')
    assert initialize_source(destination,upload)==destination.resolve()
    (destination/'object_grid_jepa'/'model.py').write_text('changed')
    with pytest.raises(ValueError,match='checksum'):
        initialize_source(destination,upload)


def test_github_notebook_bootstraps_without_upload_and_exports_revision(tmp_path):
    document=json.loads(build_notebook(tmp_path/'pilot.ipynb').read_text())
    code='\n'.join(''.join(c['source']) for c in document['cells'] if c['cell_type']=='code')
    assert 'files.upload' not in code
    assert 'https://github.com/kmylonas/3d-jepa.git' in code
    assert 'initialize_git_source(' in code
    assert 'source_git_revision.json' in code
    assert "WORK / 'bundle-manifest.json'" not in code


def test_git_setup_clones_and_restarts_at_same_commit_without_fetch(tmp_path):
    initialize=getattr(package_object_jepa,'initialize_git_source',None)
    assert callable(initialize), 'GitHub bootstrap is missing'
    origin=tmp_path/'origin';origin.mkdir()
    def git(*args):
        return subprocess.check_output(['git','-C',str(origin),*args],text=True).strip()
    git('init','-b','main')
    (origin/'model.py').write_text('version = 1\n')
    git('add','model.py')
    git('-c','user.name=Test','-c','user.email=test@example.org','-c','commit.gpgsign=false','commit','-m','first')
    revision=git('rev-parse','HEAD')
    destination=tmp_path/'work'
    assert initialize(destination,str(origin),'main')==destination.resolve()
    metadata=json.loads((destination/'source_git_revision.json').read_text())
    assert metadata['commit']==revision
    (origin/'model.py').write_text('version = 2\n')
    git('add','model.py')
    git('-c','user.name=Test','-c','user.email=test@example.org','-c','commit.gpgsign=false','commit','-m','second')
    initialize(destination,str(origin),'main')
    assert (destination/'model.py').read_text()=='version = 1\n'
    replay=tmp_path/'replay'
    initialize(replay,str(origin),revision)
    assert (replay/'model.py').read_text()=='version = 1\n'
    with pytest.raises(ValueError,match='repository'):
        initialize(destination,str(tmp_path/'other'),'main')
    (destination/'model.py').write_text('modified\n')
    with pytest.raises(ValueError,match='modified'):
        initialize(destination,str(origin),'main')


def test_drive_storage_keeps_dataset_local_and_persists_source_revision(tmp_path):
    configure=getattr(package_object_jepa,'configure_storage',None)
    assert callable(configure), 'Separate dataset and result storage is missing'
    work=tmp_path/'runtime';work.mkdir()
    (work/'source_git_revision.json').write_text('{"commit": "abc"}')
    drive=tmp_path/'drive'
    data,artifacts=configure(work,drive)
    assert data.is_relative_to(work)
    assert not data.is_relative_to(drive)
    assert artifacts==drive.resolve()
    assert (artifacts/'source_git_revision.json').read_text()=='{"commit": "abc"}'


def test_results_export_saves_models_without_dataset_or_previous_archive(tmp_path):
    export=getattr(package_object_jepa,'package_results',None)
    assert callable(export), 'Persistent results export is missing'
    work=tmp_path/'runtime';work.mkdir()
    data=work/'data';data.mkdir()
    artifacts=tmp_path/'drive';artifacts.mkdir()
    (work/'source_git_revision.json').write_text('{"commit": "abc"}')
    for name in ['manifest.json','dataset_audit.json']:(data/name).write_text('{}')
    (data/'full.npz').write_bytes(b'large dataset')
    (artifacts/'best.pt').write_bytes(b'model checkpoint')
    (artifacts/'preview').mkdir()
    (artifacts/'preview'/'cloud.npz').write_bytes(b'point cloud')
    (artifacts/'preview'/'figure.png').write_bytes(b'figure')
    for _ in range(2):
        result=export(work,data,artifacts)
        assert (artifacts/result.name).read_bytes()==result.read_bytes()
        with zipfile.ZipFile(result) as archive:
            assert set(archive.namelist())=={'best.pt','preview/figure.png','dataset_manifest.json','dataset_audit.json','source_git_revision.json'}


def test_notebook_command_forwards_stdout_and_stderr_before_child_exits(tmp_path,monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    import contextlib
    import io
    import time
    run=getattr(package_object_jepa,'run_command',None)
    assert callable(run), 'Live subprocess output forwarding is missing'
    monkeypatch.chdir(tmp_path)
    (tmp_path/'live_child.py').write_text('''import sys,time
from pathlib import Path
time.sleep(.2)  # A child may take longer to start than one heartbeat interval.
print('child ready',flush=True)
print('child diagnostic',file=sys.stderr,flush=True)
while not Path('release').exists(): time.sleep(.01)
''')
    output=io.StringIO()
    with ThreadPoolExecutor(max_workers=1) as executor,contextlib.redirect_stdout(output):
        task=executor.submit(run,'live_child',log_dir=tmp_path/'logs',heartbeat_seconds=.05)
        try:
            deadline=time.monotonic()+30
            required=['child ready','child diagnostic','still running']
            # Heartbeats can arrive before the Python child finishes starting.
            # Wait for all events; their ordering is deliberately unconstrained.
            while not all(marker in output.getvalue() for marker in required) and time.monotonic()<deadline:
                time.sleep(.01)
            assert 'child ready' in output.getvalue() and 'child diagnostic' in output.getvalue()
            assert 'still running' in output.getvalue()
            assert not task.done(), 'Output must be visible while the child is still running'
        finally:
            (tmp_path/'release').touch()
            task.result(timeout=5)
    saved=''.join(p.read_text() for p in (tmp_path/'logs').glob('*.log'))
    assert 'child ready' in saved and 'child diagnostic' in saved and 'still running' in saved
    (tmp_path/'failing_child.py').write_text('raise SystemExit(7)\n')
    with pytest.raises(subprocess.CalledProcessError) as error:run('failing_child')
    assert error.value.returncode==7


def test_training_console_is_compact_but_disk_log_keeps_complete_record(tmp_path,monkeypatch,capsys):
    monkeypatch.chdir(tmp_path)
    record=dict(step=250,loss=.03,surface_loss=.026,no_sample_loss=.034,gradient_norm=.05,
                updated=True,skipped_updates=0,mask_skip_rate=.001,
                block_surface_fractions=[.4]*16,block_volume_cells=[300]*16,
                validation=dict(block=.03,mean_block=.003,camera=.06,mean_camera=.002,variance=.0009),
                selection_score=20.)
    raw=json.dumps(record)
    (tmp_path/'training_child.py').write_text('print('+repr(raw)+',flush=True)\n')
    package_object_jepa.run_command('training_child',log_dir=tmp_path/'logs')
    screen=capsys.readouterr().out
    assert 'block_surface_fractions' not in screen and 'block_volume_cells' not in screen
    assert 'step 250' in screen and 'loss 0.03' in screen
    assert 'block/baseline 10.00' in screen and 'camera/baseline 30.00' in screen
    assert 'variance 0.0009' in screen
    saved=''.join(p.read_text() for p in (tmp_path/'logs').glob('*.log'))
    assert raw in saved
