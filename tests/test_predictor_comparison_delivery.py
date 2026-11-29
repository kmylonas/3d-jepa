import ast
import importlib.util
from pathlib import Path
import zipfile

import nbformat

ROOT=Path(__file__).resolve().parents[1]


def test_legacy_sources_stay_checkpoint_and_cache_compatible():
    from object_grid_jepa.train import source_hash as root
    from object_grid_jepa.decoding.io import decoder_source_hash
    from object_grid_jepa.student_readout.common import source_hash as student
    from object_grid_jepa.encoder_comparison.common import source_hash as comparison
    assert root()=='cdd52fd7b536791e298c1f4bb2e4db00f984cca1e0bcb505475e4595c7889fcd'
    assert decoder_source_hash()=='e4eb7eec1e86c1c5bbb977df4705201a50bcc7a48b1df25f15a9e8fe401b7183'
    assert student()=='d9d22f2b808b9fb32d985445e23267db182467c342e7bd955d6a2fa7cc8bf67c'
    assert comparison()=='50afea121e6bb3783da2b28d90e2e47b636c476700642ddc83482d21a56bcc07'


def test_new_notebook_runs_all_three_paths_and_labels_policy_difference(tmp_path):
    path=ROOT/'tools/build_predictor_comparison_notebook.py'
    assert path.is_file(), 'Three-pathway notebook builder missing'
    spec=importlib.util.spec_from_file_location('predictor_builder',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    nb=nbformat.read(module.build_notebook(tmp_path/'comparison.ipynb'),as_version=4);nbformat.validate(nb)
    code='\n'.join(c.source for c in nb.cells if c.cell_type=='code');text='\n'.join(c.source for c in nb.cells)
    for cell in nb.cells:
        if cell.cell_type=='code':ast.parse(cell.source)
    assert '/content/3d-jepa-predictor-comparison' in code and 'MyDrive/object_grid_jepa_predictor_comparison' in code
    for name in ['cache','train','evaluate']:assert f"command('object_grid_jepa.predictor_comparison.{name}'" in code
    assert "['jepa', 'random', 'predictor']" in code
    assert "'runs/mixed/last.pt'" in code and 'generate_dataset' not in code
    for s in ['observed','all grid','raw','separately','frozen','one','predictor_vs_jepa']:assert s in text.lower()
    assert 'persist_source_revision' in code and "report['cuda']" in code and 'files.download' in code
    assert 'object_grid_jepa_predictor_comparison_results.zip' in code
    # The tracked notebook must be reproducible and contain no run outputs.
    import json
    assert json.loads((ROOT/'notebooks/object_grid_jepa_predictor_comparison_colab.ipynb').read_text())==json.loads((tmp_path/'comparison.ipynb').read_text())


def test_source_bundle_and_result_export_include_pathways_not_data(tmp_path):
    from tools.package_object_jepa import build_bundle
    with zipfile.ZipFile(build_bundle(tmp_path/'source.zip')) as z:
        names=set(z.namelist())
        for path in ['object_grid_jepa/predictor_comparison/evaluate.py','object_grid_jepa/predictor_comparison/README.md',
                     'notebooks/object_grid_jepa_predictor_comparison_colab.ipynb']:
            assert path in names
        assert not any('/outputs/' in n or '/artifacts/' in n for n in names)
    from tools.build_decoder_notebook import package_decoder_results
    artifacts=tmp_path/'artifacts';artifacts.mkdir()
    for arm in ['jepa','random','predictor']:
        p=artifacts/'runs'/arm;p.mkdir(parents=True);(p/'best.pt').write_bytes(b'head')
    (artifacts/'cache.npy').write_bytes(b'not for export')
    with zipfile.ZipFile(package_decoder_results(artifacts,tmp_path/'results.zip')) as z:
        assert all(f'runs/{arm}/best.pt' in z.namelist() for arm in ['jepa','random','predictor'])
        assert 'cache.npy' not in z.namelist()
