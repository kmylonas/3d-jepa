# Local Geometry Decoder Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Decode the frozen mixed JEPA's local features into inspectable surfaces and evaluate unseen geometry.

**Architecture:** A shared local occupancy MLP is trained on frozen complete-cloud teacher features; the same decoder then reads predicted cell features from camera partials. Archive restoration, feature caching, training, geometric assessment and figures are separate modules in a new decoding subpackage.

**Tech Stack:** PyTorch, NumPy, Trimesh, SciPy, scikit-image, Matplotlib; Colab for expensive extraction/training/evaluation.

**Spec:** docs/superpowers/specs/2026-11-27-local-geometry-decoder-design.md

## Global Constraints

- Frozen mixed checkpoint; no original JEPA source changes or training.
- Local cell latent plus query coordinates only; MLP3x128, one logit.
- Preserve archived manifest/splits; defaults3000 updates,4x1024 queries, validation100, mesh64^3, four test views.
- Dataset/features local; outputs/checkpoints/logs on Drive; hardware detected.
- CPU-friendly local checks; full GPU decoder results are not claimed locally.

## Review Focus

- Labels describe the enclosed polygonal mesh volume, not sampled-surface presence.
- No neighboring/visible feature leakage or full-object input to the predictor.
- Teacher/predictor feature alignment, strict cache/checkpoint provenance and exact resume.
- Empty/full occupancy fields, coordinate-axis conventions, visibility boundary and failed-reconstruction denominators.
- Safe archive restoration, Drive storage separation, source-hash compatibility and complete notebook dependencies.

### Task 1: Local geometry and decoder

Files: decoding/{__init__,config,geometry,model}.py; tests/test_decoder_geometry.py.
Interfaces: solid_occupancy(record, xyz), LocalOccupancyDecoder, decode_field,
field_to_mesh, geometric_metrics. Tests compare analytic labels with saved mesh,
cell-local isolation, gradient isolation, known field mesh axes and empty cases.

- [x] Write failing geometry/locality tests and inspect failures.
- [x] Implement geometry/MLP/extraction; run meaningful mesh round-trip checks.
- [x] Commit tested task and record evidence below.

### Task 2: Archive restore, frozen cache and train/resume

Files: decoding/{io,cache,train}.py; tests/test_decoder_pipeline.py.
Interfaces: restore_inputs, load_frozen_jepa, prepare_cache, train_decoder.
Tests cover path traversal/config mismatch, unchanged manifest, frozen weights,
teacher caches, masked inference input separation, validation selection and
next-step resume equivalence.

- [x] Write failing restore/freeze/resume tests and inspect failures.
- [x] Implement resumable caches/training and logs; tiny CPU-only integration.
- [x] Commit tested task and record evidence below.

### Task 3: Inference controls, metrics and visualization

Files: decoding/{evaluate,visualize}.py; tests/test_decoder_evaluation.py.
Interfaces: evaluate_decoder, render_comparison; controls teacher/predicted/mean/
wrong/same-family context; fixed queries and per-object metrics.

- [x] Write failing failure-accounting/visibility/geometry tests.
- [x] Implement metrics, predetermined multi-view figures and meshes, reports.
- [x] Verify small reference geometry/plot rendering, run task suite, commit.

### Task 4: Colab delivery and final review

Files: tools/build_decoder_notebook.py, notebooks/object_grid_jepa_decoder_colab.ipynb,
decoding/README.md, pyproject.toml, tools/package_object_jepa.py; tests/test_decoder_delivery.py.

- [x] Write failing notebook/archive/storage checks.
- [x] Build GitHub+Drive restore workflow, hardware gates, cache/smoke/train/eval,
  display figures, download outputs, optional shutdown; update source bundle.
- [x] Run complete tests, notebook schema/AST and portable bundle checks.
- [x] Fresh whole-branch review, one regression-tested fix pass; commit and push
  the authorized repository update; verify remote and delivery links.

## Execution ledger

- Ruling: continue in the existing checkout on a new codex/local-geometry-decoder
  branch rather than asking for another workspace — the project already uses
  this in-place workflow and the user's older untracked examples are preserved.
  Cost: no separate worktree; mitigation: narrow staging and new decoding package.
- Architecture/scope comes from the approved conversation; execute inline without
  reopening design choices. One fresh review is required at the end.
- Task1: six geometry/locality tests failed before implementation, then passed.
  Analytic labels matched independent mesh.contains checks for rotated/jittered
  boxes, cans and bottles including near-surface queries. Dense off-center sphere
  extraction preserves xyz axes; empty/full fields are explicit; identical mesh
  distance is zero and missing surfaces incur a finite failure penalty.

- Task2: archive traversal, exact manifest restoration, frozen teacher agreement,
  stale-cache rejection, optimizer/RNG next-update equivalence and idempotent
  tiny training resume passed. Full tracked suite:46 passed.
- Task3: three evaluation tests RED→GREEN, including partial-only inference,
  deranged controls, failure accounting and repeated three-family integration.
  Added a RED→GREEN corruption test for cache metadata/feature bytes. Full suite:
  53 passed. Tiny rendered figure inspected; no trained surface quality claimed.
  Real saved archive confirms the mixed checkpoint is step5000 and matches the
  archived dataset hash. All dense pilot work remains in Colab.

- Final review: one fresh read-only reviewer, all five Important findings fixed
  in one regression-tested pass: zero-area marching-cubes output is penalized;
  actual feature-content digests plus extraction/inference precision/runtime bind
  resume; separate decoder checkout and preserved Drive provenance; original
  JEPA source hash verified; archive SHA copies/current-member validation stop
  stale-file substitution. Six regression tests observed RED then GREEN.
- Final: minor (deferred): an externally deleted PLY is not regenerated when its
  completed case JSON/figure remain; retain mesh outputs when resuming evaluation.
- Final: minor (deferred): the Markdown table shows total cases; consult JSON
  per-metric case counts for undefined-IoU denominators.
- Final: Ruling: separately trained predictor-feature decoder remains a later
  diagnostic, as approved; current teacher-trained transfer may fail even if
  predictor features contain geometry.
- Final: Ruling: trained reconstruction quality/full-pilot duration require the
  user's Colab GPU run; local verification establishes pipeline correctness only.
- Delivery verified: pushed to GitHub main; fresh remote clone59 tests passed;
  raw published notebook matches the tested24-cell notebook exactly. Portable
  source bundle59 tests passed; pip check clean; legacy root Python byte-identical;
  the actual user archive and mixed checkpoint source hash load successfully.
- Completion: notebook/CPU verification only; no full GPU training executed locally.
