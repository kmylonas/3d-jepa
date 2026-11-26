import ast
import json
from pathlib import Path
import zipfile
import pytest

from tools.package_object_jepa import build_bundle,build_notebook,safe_extract,initialize_source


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
