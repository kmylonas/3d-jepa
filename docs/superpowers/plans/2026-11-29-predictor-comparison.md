# Predictor pathway comparison implementation plan

> **For agentic workers:** Use superpowers:executing-plans task by task.

**Goal:** Deliver a runnable three-pathway comparison using frozen final encoder/predictor and separately fitted geometry heads.
**Architecture:** New predictor_comparison package reuses immutable geometry and matched-training primitives. Separate notebook/output identities preserve old artifacts.
**Tech Stack:** PyTorch, NumPy, trimesh, matplotlib, Colab.
**Spec:** docs/superpowers/specs/2026-11-29-predictor-comparison-design.md

## Global Constraints
- Keep old root, decoding, student_readout and encoder_comparison Python source bytes unchanged.
- No GPU assumptions; full computation in detected Colab GPU runtime, tiny CPU tests only.
- Use full-cloud training, distinct heads with matched initialization/supervision/schedule and independent validation selection.
- No EMA teacher forward calls. Predictor raw outputs, original observed-cell inference context; explicitly document dense encoder-only context difference.
- Existing user authorization covers delivery to GitHub main; execute inline without another approval menu.

## Review Focus
- Completed real mixed last.pt compatibility and checkpoint fingerprint validation.
- Predictor path truly executes trained predictor and excludes teacher/hidden points at partial inference.
- Third arm included in all pairing, artifact resumption and matched-head checks.
- Interrupted runs and changed numerical runtime cannot silently reuse stale results.
- Notebook isolation/export excludes large local data and preserves original workflows.

### Task 1: Three frozen pathways and matched decoder training
**Files:** new predictor_comparison/common.py, cache.py, train.py; tests/test_predictor_comparison.py.
**Interfaces:** load_pathways(checkpoint,data_hash,device,verification) -> models,metadata; features_for(arm,model,cloud) -> ordered dense features; Records -> shared queries/labels; train_decoders -> three fitted heads.
- [ ] Write tests for frozen model identity, predictor execution without teacher, raw output preservation and shared supervision/matched heads/resume.
- [ ] Run tests; expected missing new module failure.
- [ ] Implement new package using immutable previous primitives, active state hashes and three-arm provenance.
- [ ] Run tests; expected PASS. Commit task.

### Task 2: Three-way paired geometry assessment and figures
**Files:** new predictor_comparison/evaluate.py, visualize.py; tests/test_predictor_comparison_evaluation.py.
**Interfaces:** consumes Task1 Records/pathways/heads; evaluate_comparison -> three-arm report with gains per contrast and full/partial; render_comparison -> 2x4 front/back PNGs.
- [ ] Write tests for all three contrasts, paired object clustering, missing arms and tiny end-to-end evaluation/resume/corruption guards.
- [ ] Run tests; expected missing evaluation module failure.
- [ ] Extend immutable previous assessment to three arms, independent validation selection, six case rows, artifact checks, explicit context policies and absolute F-scores.
- [ ] Run tests; expected PASS. Commit task.

### Task 3: Colab delivery and verification
**Files:** new tools/build_predictor_comparison_notebook.py, notebooks/object_grid_jepa_predictor_comparison_colab.ipynb, package README, docs; modify bundle allowlist, .gitignore, root README; tests/test_predictor_comparison_delivery.py.
**Interfaces:** consumes three-arm CLI cache/train/evaluate; standalone Colab restores existing archives and exports separate results.
- [ ] Write notebook AST/schema, command/path, bundle/export and old source hash preservation tests.
- [ ] Run tests; expected missing builder failure.
- [ ] Build notebook with three-arm fitting/curves/paired report/figures and clear inference policies; update scoped documentation and packaging.
- [ ] Run full suite; expected PASS. Inspect tiny output PNG and real checkpoint compatibility without full forward. Commit task.
- [ ] Run one fresh-context whole-branch review; regression-test any important findings, record outcomes, then deliver authorized GitHub update.
