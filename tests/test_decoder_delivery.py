import ast
import importlib.util
import json
from pathlib import Path
import zipfile

import nbformat

ROOT=Path(__file__).resolve().parents[1]


def builder():
    path=ROOT/'tools/build_decoder_notebook.py'
    assert path.is_file(), 'Decoder Colab builder is missing'
    spec=importlib.util.spec_from_file_location('decoder_notebook_builder',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def test_decoder_notebook_is_valid_and_restores_archives_without_regeneration(tmp_path):
    module=builder();path=module.build_notebook(tmp_path/'decoder.ipynb')
    nb=nbformat.read(path,as_version=4);nbformat.validate(nb)
    code='\n'.join(c.source for c in nb.cells if c.cell_type=='code')
    for cell in nb.cells:
        if cell.cell_type=='code':ast.parse(cell.source)
    assert "command('object_grid_jepa.decoding.io'" in code and 'object_grid_jepa_dataset.zip' in code
    assert 'object_grid_jepa_results.zip' in code and "'runs/mixed/best.pt'" in code
    assert 'hardware_report' in code and "report['cuda']" in code
    assert 'object_grid_jepa.decoding.cache' in code and 'object_grid_jepa.decoding.train' in code
    assert 'object_grid_jepa.decoding.evaluate' in code
    assert 'generate_dataset' not in code and "command('object_grid_jepa.data'" not in code
    assert "'.[dev,decoder]'" in code and 'RESUME' not in code  # auto-detect checkpoint
    assert 'files.download' in code and 'DISCONNECT_WHEN_DONE = False' in code


def test_source_bundle_includes_decoder_without_output_caches(tmp_path):
    from tools.package_object_jepa import build_bundle
    path=build_bundle(tmp_path/'source.zip')
    with zipfile.ZipFile(path) as z:
        names=set(z.namelist())
        assert 'object_grid_jepa/decoding/evaluate.py' in names
        assert 'object_grid_jepa/decoding/README.md' in names
        assert 'notebooks/object_grid_jepa_decoder_colab.ipynb' in names
        assert not any('/outputs/' in n or '/artifacts/' in n for n in names)


def test_decoder_results_export_excludes_input_and_feature_archives(tmp_path):
    module=builder();output=tmp_path/'outputs';output.mkdir()
    for name in ['best.pt','results.json','points.npy','cloud.npz','data.zip','object_grid_jepa_results.zip']:
        (output/name).write_bytes(b'content')
    result=module.package_decoder_results(output,tmp_path/'decoder_results.zip')
    with zipfile.ZipFile(result) as z:
        assert set(z.namelist())=={'best.pt','results.json'}


def test_decoder_has_its_own_checkout_separate_from_existing_pilot(tmp_path):
    notebook=json.loads(builder().build_notebook(tmp_path/'decoder.ipynb').read_text())
    code='\n'.join(''.join(c['source']) for c in notebook['cells'] if c['cell_type']=='code')
    assert "Path('/content/3d-jepa-decoder')" in code
    assert "Path('/content/3d-jepa')" not in code
