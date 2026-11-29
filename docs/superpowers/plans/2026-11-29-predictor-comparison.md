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
- [x] Write tests for frozen model identity, predictor execution without teacher, raw output preservation and shared supervision/matched heads/resume.
- [x] Run tests; expected missing new module failure.
- [x] Implement new package using immutable previous primitives, active state hashes and three-arm provenance.
- [x] Run tests; expected PASS. Commit task.

### Task 2: Three-way paired geometry assessment and figures
**Files:** new predictor_comparison/evaluate.py, visualize.py; tests/test_predictor_comparison_evaluation.py.
**Interfaces:** consumes Task1 Records/pathways/heads; evaluate_comparison -> three-arm report with gains per contrast and full/partial; render_comparison -> 2x4 front/back PNGs.
- [x] Write tests for all three contrasts, paired object clustering, missing arms and tiny end-to-end evaluation/resume/corruption guards.
- [x] Run tests; expected missing evaluation module failure.
- [x] Extend immutable previous assessment to three arms, independent validation selection, six case rows, artifact checks, explicit context policies and absolute F-scores.
- [x] Run tests; expected PASS. Commit task.

### Task 3: Colab delivery and verification
**Files:** new tools/build_predictor_comparison_notebook.py, notebooks/object_grid_jepa_predictor_comparison_colab.ipynb, package README, docs; modify bundle allowlist, .gitignore, root README; tests/test_predictor_comparison_delivery.py.
**Interfaces:** consumes three-arm CLI cache/train/evaluate; standalone Colab restores existing archives and exports separate results.
- [x] Write notebook AST/schema, command/path, bundle/export and old source hash preservation tests.
- [x] Run tests; expected missing builder failure.
- [x] Build notebook with three-arm fitting/curves/paired report/figures and clear inference policies; update scoped documentation and packaging.
- [x] Run full suite; expected PASS. Inspect tiny output PNG and real checkpoint compatibility without full forward. Commit task.
- [x] Run one fresh-context whole-branch review; regression-test any important findings, record outcomes, then deliver authorized GitHub update.

## Execution and review record

Tasks completed inline on codex/predictor-pathway-comparison. Original checkpoint,
decoder, student-readout and two-encoder-comparison source hashes remain unchanged.
A real completed mixed checkpoint (5000 updates, seed0) loads into all three frozen
paths on CPU without performing a full-resolution forward pass. Tiny integration
figures were visually checked; scientific results require the Colab GPU run.

One fresh whole-branch review identified two Important guards: smoke/different
training protocols could qualify as main runs, and geometry dependency versions
were missing from saved-case identity. Both received failing regression tests
before fixes: requested training fields now match the checkpoint configuration,
and scikit-image/trimesh/rtree/SciPy/matplotlib/Pillow versions bind assessment reuse.
Assessment-only query chunk size remains independently configurable.

Deferred minor: inherited scalar token_policy and normalization fields still
reflect the original encoder loader; the authoritative token_policies and
feature_normalization maps correctly describe each of the three pathways.

Ruling: GPU performance and scientific outcomes are left to the user's Colab run,
as required by AGENTS.md; local work verifies tiny CPU fixtures and real-checkpoint
loading only. The remaining uncertainty is full-workload GPU runtime and results.

Final verification:100 tests passed in20.42 seconds. Both Important fixes passed
their failing-first regressions; original checkpoint source hashes remain unchanged.
