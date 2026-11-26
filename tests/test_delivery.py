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
