import ast
import importlib.util
from pathlib import Path
import zipfile

import nbformat

ROOT=Path(__file__).resolve().parents[1]


def test_existing_jepa_and_decoder_source_hashes_stay_compatible():
    from object_grid_jepa.train import source_hash
    from object_grid_jepa.decoding.io import decoder_source_hash
    assert source_hash()=='cdd52fd7b536791e298c1f4bb2e4db00f984cca1e0bcb505475e4595c7889fcd'
    assert decoder_source_hash()=='e4eb7eec1e86c1c5bbb977df4705201a50bcc7a48b1df25f15a9e8fe401b7183'


def test_notebook_uses_final_student_and_separate_paths_and_no_old_training(tmp_path):
    path=ROOT/'tools/build_student_readout_notebook.py'
    assert path.is_file(),'Student readout Colab builder is missing'
    spec=importlib.util.spec_from_file_location('student_builder',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    notebook=module.build_notebook(tmp_path/'student.ipynb');nb=nbformat.read(notebook,as_version=4);nbformat.validate(nb)
    code='\n'.join(c.source for c in nb.cells if c.cell_type=='code')
    text='\n'.join(c.source for c in nb.cells)
    for cell in nb.cells:
        if cell.cell_type=='code':ast.parse(cell.source)
    assert "Path('/content/3d-jepa-student-readout')" in code
    assert 'MyDrive/object_grid_jepa_student_readout' in code
    assert 'object_grid_jepa.student_readout.common' in code
    assert "'runs/mixed/last.pt'" in code
    for stage in ['cache','train','evaluate']:assert f"command('object_grid_jepa.student_readout.{stage}'" in code
    assert "command('object_grid_jepa.decoding.train'" not in code and 'generate_dataset' not in code
    assert "report['cuda']" in code and 'persist_provenance' in code and 'files.download' in code
    assert 'zero point content' in text and 'front' in text.lower() and 'back' in text.lower()
    assert 'same decoder' in text.lower()


def test_bundle_contains_student_modules_and_notebook(tmp_path):
    from tools.package_object_jepa import build_bundle
    with zipfile.ZipFile(build_bundle(tmp_path/'source.zip')) as z:
        names=set(z.namelist())
        assert 'object_grid_jepa/student_readout/evaluate.py' in names
        assert 'object_grid_jepa/student_readout/README.md' in names
        assert 'notebooks/object_grid_jepa_student_readout_colab.ipynb' in names
        assert not any('/outputs/' in name or '/artifacts/' in name for name in names)


def test_pinning_existing_checkout_to_its_same_sha_preserves_local_ref(tmp_path):
    path=ROOT/'tools/build_student_readout_notebook.py'
    spec=importlib.util.spec_from_file_location('student_builder',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    resolve=getattr(module,'checkout_ref',None)
    assert callable(resolve),'Same-commit local checkout replay is missing'
    (tmp_path/'source_git_revision.json').write_text('{"commit":"same-sha","requested_ref":"main"}')
    assert resolve(tmp_path,'same-sha')=='main'
    assert resolve(tmp_path,'different-sha')=='different-sha'
