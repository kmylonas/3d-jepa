# Random Encoder Baseline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans inline. Steps use checkbox syntax.

**Goal:** Compare geometry readout from JEPA-trained and untrained frozen encoders under an identical decoder-fitting procedure.

**Architecture:** New encoder_comparison package owns paired caches, two independently fitted heads, paired evaluation and plots; reuses immutable earlier primitives and restoration.

**Tech Stack:** PyTorch/NumPy/Trimesh/Matplotlib, GitHub Colab notebook.

**Spec:** docs/superpowers/specs/2026-11-27-random-encoder-baseline-design.md

## Global Constraints

- Frozen final JEPA student versus same-architecture untrained Encoder; original run seed for random initialization.
- Separate heads, identical initial weights, shared queries/labels/object schedule,3x128,3000 updates, validation100.
- Full-cloud decoder training only; same all-grid full/partial assessment, no predictor/teacher.
- Existing splits/data;4 views/45 objects,64³ queries; errors penalize missing surfaces.
- Paired object bootstrap, valid-pair counts, one-seed limitation explicit.
- Prior root, decoding and student_readout Python immutable; caches local, outputs Drive; CPU-friendly local tests only.

## Review Focus

- Random features never include pretrained weights; seed and encoder identity reproducible.
- Equal decoder initialization, training schedule/targets and validation-only selection.
- Full geometry never enters partial features; matched extraction runtime and full/hidden scoring.
- Paired uncertainty uses matched object/view cases, includes failures, handles undefined metrics.
- Resume/content signatures and PNG/PLY integrity; fresh Colab startup and complete source export.

### Task 1: Paired encoders, cache and fitted readouts

Files: encoder_comparison/{__init__,common,cache,train}.py; tests/test_encoder_comparison.py.
Interfaces: load_encoders, state_hash, prepare_cache, Records(root,arm,split), train_decoders.

- [x] Write/run failing tests for deterministic untrained initialization, frozen encoders, shared exact targets, identical head initialization, full-only fitting and resume/corruption guards.
- [x] Implement paired metadata, bounded feature extraction and separate matched heads.
- [x] Run `.venv-maniskill/bin/python -m pytest tests/test_encoder_comparison.py -q`; Expected all pass. Commit.

### Task 2: Paired assessment and pictures

Files: encoder_comparison/{evaluate,visualize}.py; tests/test_encoder_comparison_evaluation.py.
Interfaces: paired_gains(rows), evaluate_comparison, render_comparison.

- [x] Write/run failing paired-statistics and tiny end-to-end full/partial assessment tests.
- [x] Implement matched conditions, penalties/valid-pair counts, front/back plots and checksum resume.
- [x] Run task tests and inspect a tiny PNG; Expected full/partial both arms and stable resume; commit.

### Task 3: Colab and delivery

Files: tools/build_encoder_comparison_notebook.py, notebooks/object_grid_jepa_encoder_comparison_colab.ipynb,
encoder_comparison/README.md, README.md, tools/package_object_jepa.py; tests/test_encoder_comparison_delivery.py.

- [x] Write/run failing notebook/source/compatibility tests.
- [x] Build separate matched Colab workflow, detected hardware, archives, two cache/train/eval arms, curves/export.
- [x] Full tests, notebook AST/schema, source bundle and immutable-source checks; Expected pass.
- [x] One fresh whole-branch review; regression-test Important fixes; push main and verify fresh remote clone/notebook.

## Execution ledger

- User approval is the annotation accepting the same decoder training on an untrained frozen encoder.
- One matched initialization is the initial pilot; repeat seeds later if needed.
- Fresh branch in the existing checkout preserves unrelated untracked examples.
- Independent new package preserves the source hashes of earlier trained models.

- Task1:4 tests RED→GREEN; exact original initialization, frozen weights, shared targets matching previous queries, equal head initialization, resume and changed-runtime/source guards.
- Task2:2 evaluation tests RED→GREEN, including unequal-view-count paired
  object means, undefined pairs, missing/duplicate pair rejection, same-case
  full/partial assessment and checksum regeneration. Tiny plots inspected;
  no scientific quality claim from two-update fixtures. Full suite85 passed.
- Task3: notebook AST/schema and source archive tests pass. Full suite88 passed;
  pip check clean. Actual final JEPA step5000/original seed0 inspected without a
  scientific forward; fresh random Encoder state exactly matches original initialization.
  All previous source-bound Python remains byte-identical to6680d28.
- Final review: one fresh gpt-6.2-astra reviewer; two Important findings fixed in
  one regression-tested pass. A selection manifest binds best.pt bytes/step/BCE
  to the completed run minimum. Case envelopes bind protocol plus metrics and
  artifact digests, rejecting foreign/edited reused results. Three regression
  cases observed RED→GREEN; full suite88 passed.
- Final: minor (deferred): absolute full/hidden F-scores are available in JSON;
  the displayed Markdown reports their gains but not their absolute values.
- Final: Ruling: scientific effect size and GPU runtime are left for the user's
  Colab run under the compute constraint. Cost: pipeline correctness only locally.
- Final: Ruling: keep the approved one-initialization pilot. Object-bootstrap
  intervals are conditional on that seed; cross-seed variation remains unmeasured.
- Delivery complete: code pushed to GitHub main; fresh remote clone88 tests
  passed. Published24-cell notebook matches tested source byte-for-byte. Prior
  checkpoints remain compatible. Full scientific comparison awaits the GPU run.
