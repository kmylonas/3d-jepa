# Student Encoder Readout Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans inline. Steps use checkbox syntax.

**Goal:** Train a local geometry decoder on frozen final-student full-cloud features and assess full/partial encoder-only reconstructions with readable front/back figures.

**Architecture:** New student_readout package imports immutable original geometry/MLP/training primitives. It owns final-checkpoint restoration, student feature caches, decoder training, full/partial assessment and visualization.

**Tech Stack:** PyTorch, NumPy, Trimesh, Matplotlib, existing Colab tools.

**Spec:** docs/superpowers/specs/2026-11-27-student-encoder-readout-design.md

## Global Constraints

- Final mixed/last student weights frozen; no predictor or teacher feature calls.
- Train only full-cloud student features; test full and partial with the same decoder.
- Dense grid includes position-only no-sample cells; label this diagnostic clearly.
- MLP3x128,3000 updates, four objects x1024 queries,64³ extraction,4/24 views.
- Existing split and archives; caches temporary, outputs Drive; dynamic hardware.
- Legacy JEPA and decoding Python byte-identical; separate student cache/output/source identity.
- CPU-only tiny local tests; one fresh whole-branch review, then authorized push.

## Review Focus

- Final student versus EMA/selected checkpoint; full-only decoder training.
- No full geometry leaking into partial feature extraction; all grid cells independently addressed.
- Content/source/precision checks on resume and old-checkpoint compatibility.
- Failure and undefined-metric accounting, delivered meshes/figures on resumed evaluation.
- Colab reused-runtime source conflicts, correct archives, no caches in Drive exports.

### Task 1: Frozen student cache and decoder training

Files: student_readout/{__init__,common,cache,train}.py; tests/test_student_readout.py.
Interfaces: restore_inputs, load_student, student_features(encoder,xyz), prepare_cache,
Records(cache,split), train_decoder. Cache stores features.npy, queries.npy, occupancy.npy.

- [x] Write tests for final-last restore, student-only all-cell extraction, feature/cache provenance and full-only train/resume.
- [x] Run `.venv-maniskill/bin/python -m pytest tests/test_student_readout.py -q`; Expected missing-package failures.
- [x] Implement direct student extraction, exact labels, source-bound cache and bounded local decoder trainer.
- [x] Run task tests; Expected all pass, tiny encoder parameters unchanged; commit.

### Task 2: Full/partial evaluation and front/back plots

Files: student_readout/{evaluate,visualize}.py; tests/test_student_readout_evaluation.py.
Interfaces: evaluate_decoder(data,checkpoint,cache,decoder_checkpoint,output,config,verification), render_comparisons.

- [x] Write tests for partial-only input, both input conditions, controls, explicit failures, resume deliverables.
- [x] Run targeted tests; Expected missing evaluation/renderer failure.
- [x] Implement same-decoder assessment and fixed-ID paired front/back figures with legible overlays.
- [x] Run tiny integrated assessment, inspect rendered PNG; Expected matched frames, both colored shapes visible; commit.

### Task 3: Colab delivery, compatibility and review

Files: tools/build_student_readout_notebook.py, notebooks/object_grid_jepa_student_readout_colab.ipynb,
student_readout/README.md, README.md, tools/package_object_jepa.py, tests/test_student_readout_delivery.py.

- [x] Write/run failing notebook, archive and legacy-source compatibility tests.
- [x] Build separate checkout/Drive paths, restore final weights, cache/train/eval/export with live logs.
- [x] Full tests, notebook AST/schema and portable bundle; Expected pass, no original Python changes.
- [x] One fresh review; regression-test Important fixes; push main, verify remote fresh clone and notebook.

## Execution ledger

- Scope is the user's explicit full-training/both-input evaluation clarification.
- Continue in the existing checkout on a fresh branch and preserve older untracked examples.
- Dense-grid partial encoding is an explicit experiment choice; absent sample content is zero plus position, with no hidden-point queries or predictor calls.
- Preserve old source-bound decoder experiment by adding a new package rather than modifying its hashed Python files; a small trainer adapter is needed for correctly labeled student provenance.

- Task1:4 tests RED→GREEN; final-last archive selection, normalized student-only all-grid features, full-only cache, corruption checks and decoder resume verified.
- Task2:3 evaluation tests RED→GREEN; same-decoder full/partial conditions,
  partial-only XYZ extraction, exact resumed cases and missing PLY regeneration.
  Renderer inspected with explicitly synthetic mesh perturbation: blue edges and
  orange samples both legible, front/back solid views and shared bounds preserved.
  Existing source hash checks remain exact. Full suite69 passed.

- Task3 verification: notebook AST/schema and portable source bundle76 tests pass;
  pip check clean. Actual mixed/last.pt loads with completed step5000. Every prior
  root JEPA and decoding Python file remains byte-identical to12cfd49.
- Final review: one fresh gpt-6.2-astra reviewer. Four Important findings fixed
  in one pass with observed RED→GREEN regressions: resolved SHA resume in Drive
  and an existing checkout, final run budget check, full/partial extraction
  signature equality, SHA256 artifact verification on completed-case reuse.
  Full suite76 passed; no scientific GPU run performed locally.
- Final: minor (deferred): restore adapter requires both mixed/best.pt and
  mixed/last.pt in the original results ZIP; only last.pt supplies encoder
  features. The user's original ZIP includes both. Last-only repacking support
  is not part of this delivery.
- Final: Ruling: dense-grid partial encoding remains the documented experiment
  choice; no-sample tokens use zero content plus position. Cost: this differs
  from the JEPA observed-token context and includes full-to-partial shift.
- Final: Ruling: scientific geometry quality and full GPU performance require
  the user's Colab run. Cost: local tests establish pipeline correctness only.
- Delivery complete: pushed code to main; fresh GitHub clone76 tests passed.
  Published24-cell notebook matches tested source byte-for-byte. Old source
  fingerprints remain unchanged. GPU training/assessment awaits the user's Colab run.
