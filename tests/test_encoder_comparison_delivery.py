import ast
import importlib.util
from pathlib import Path
import zipfile

import nbformat

ROOT=Path(__file__).resolve().parents[1]


def test_prior_student_source_remains_checkpoint_compatible():
    from object_grid_jepa.student_readout.common import source_hash
    assert source_hash()=='d9d22f2b808b9fb32d985445e23267db182467c342e7bd955d6a2fa7cc8bf67c'


def test_comparison_notebook_fits_both_heads_and_keeps_outputs_separate(tmp_path):
    path=ROOT/'tools/build_encoder_comparison_notebook.py'
    assert path.is_file(),'Matched encoder comparison notebook builder is missing'
    spec=importlib.util.spec_from_file_location('comparison_builder',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    nb=nbformat.read(module.build_notebook(tmp_path/'comparison.ipynb'),as_version=4);nbformat.validate(nb)
    code='\n'.join(c.source for c in nb.cells if c.cell_type=='code');text='\n'.join(c.source for c in nb.cells)
    for cell in nb.cells:
        if cell.cell_type=='code':ast.parse(cell.source)
    assert '/content/3d-jepa-encoder-comparison' in code and 'MyDrive/object_grid_jepa_encoder_comparison' in code
    for name in ['cache','train','evaluate']:assert f"command('object_grid_jepa.encoder_comparison.{name}'" in code
    assert "'runs/mixed/last.pt'" in code and 'generate_dataset' not in code
    assert 'persist_source_revision' in code and 'files.download' in code and "report['cuda']" in code
    assert 'both decoders' in text.lower() and 'paired' in text.lower() and 'one' in text.lower()


def test_source_archive_contains_comparison_modules(tmp_path):
    from tools.package_object_jepa import build_bundle
    with zipfile.ZipFile(build_bundle(tmp_path/'source.zip')) as z:
        names=set(z.namelist())
        assert 'object_grid_jepa/encoder_comparison/evaluate.py' in names
        assert 'object_grid_jepa/encoder_comparison/README.md' in names
        assert 'notebooks/object_grid_jepa_encoder_comparison_colab.ipynb' in names
        assert not any('/outputs/' in n or '/artifacts/' in n for n in names)
