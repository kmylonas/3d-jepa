# Object-grid JEPA Implementation Plan

> **For agentic workers:** Use superpowers:executing-plans to implement this plan task by task. Track progress below and in the execution ledger.

**Goal:** Deliver the approved object-grid JEPA pilot with tested geometry/model/training/evaluation code, inspectable local examples, and a self-contained runnable Colab bundle.

**Architecture:** Procedural meshes provide full surface clouds and calibrated first-hit camera clouds. A point MLP pools into fixed 3D grid tokens; an online Transformer, EMA teacher and mask-query predictor perform latent prediction. A/B masks, controlled validation, frozen probes and baselines make the results assessable.

**Tech Stack:** Python 3.10+, NumPy, Trimesh/rtree, PyTorch SDPA, Matplotlib, scikit-learn, pytest, Colab notebook.

**Spec:** `docs/superpowers/specs/2026-11-26-object-grid-jepa-pilot-design.md` (binding).

## Global Constraints

- CPU-friendly local checks; bulk generation, training and evaluation prepared for the user's GPU Colab runtime.
- Detect GPU model/VRAM/precision before benchmarking microbatch. Never silently change scientific resolution/configuration to fit hardware.
- Fixed 16 cm cube, 16^3 grid, 1 cm cells; student width96/depth4, predictor width48/depth2, four heads; EMA teacher.
- Full cloud 8192 points; partial128x128 depth camera, at most4096 points. XYZ only; no hidden geometry in inference query selection.
- 300 shapes split210/45/45 by shape ID. Block-only versus50/50 block/camera examples; equal example weighting after surface/no-sample balancing.
- No geometry decoder or costly local training. Keep existing examples intact.

## Review Focus

- Hidden points removed before any learned online pooling; teacher gradient and EMA timing.
- Empty versus unknown, grid boundary handling, first-hit visibility, partially observed cells, and point padding.
- Split/manifest leakage, changed data/config on resume, and deterministic view/mask validation.
- CUDA memory trial/precision/scaler/OOM recovery and full scientific config unchanged.
- Baseline fit splits, object-weighted selection/uncertainty, collapse guards and novel-view versus unseen-object interpretation.

### Task 1: Geometry, dataset and visual inspection

**Files:** `pyproject.toml`, `object_grid_jepa/{config.py,geometry.py,data.py,preview.py}`, `tests/test_data_geometry.py`.

**Interfaces:** `GridConfig` fixed addresses/centers, `make_manifest` stable geometry IDs/splits; `make_mesh`, `sample_surface`, `make_camera`, `render_depth`, `backproject`, `generate_dataset`, `load_record`; atomic per-object/view NPZ cache and hashed manifest.

- [x] Write tests for watertight shape extents, disjoint reproducible splits/hashes, pixel-depth-world roundtrip, first-hit cube depth, unknown depth, grid boundaries, mixed visibility and query independence. Run and inspect expected missing-feature failures.
- [x] Implement deterministic shape and camera generation, lazy training and held-out caches, coverage and visibility audits, and CPU preview.
- [x] Run the task suite and baseline tests; inspect generated RGB/depth/full/partial/grid figures.

### Task 2: Model and masking

**Files:** `object_grid_jepa/{model.py,masking.py}`, `tests/test_model.py`.

**Interfaces:** `JEPAConfig`, `GridJEPA.encode_context(full,partial,mask,mode)`, `target(full)`, `predict(partial)` (no full input), `update_teacher(momentum)`, `balanced_loss(pred,target,targets,surface)`, block-mask sampler with logged rejection.

- [x] Write failing tests for per-cell pooling permutation/point-padding invariance, mask leakage, fixed3D positions, all-cell inference, teacher freeze/exact EMA, independent-pointset robustness and equal per-example loss.
- [x] Implement point embedding, SDPA Transformer blocks, query predictor, dense full teacher, strict block/camera context paths and per-example balanced loss.
- [x] Run full CPU tests plus one actual-resolution forward/backward check; no learning run locally.

### Task 3: Colab training and assessment engine

**Files:** `object_grid_jepa/{runtime.py,train.py,evaluate.py}`, `tests/test_training.py`.

**Interfaces:** hardware report, safe microbatch benchmark; CLI train with smoke/full mode; atomic resumable checkpoint (model/optimizer/scaler/RNG/config/data hash/step); fixed validation and training-only per-cell means; evaluation probes/controls and object bootstrap.

- [x] Write failing tests for variable-target-count accumulation, EMA only on optimizer step, exact resume equivalence and incompatible-config/data rejection, validation ratios/collapse eligibility, and per-object aggregation/bootstrap.
- [x] Implement CUDA-gated workloads, adaptive microbatch without changing scientific config, deterministic train/validation manifests and paired initialization A/B, optimizer schedule/scaler, progress/checkpoints, latent metrics and frozen probes/controls.
- [x] Exercise tiny CPU integration via explicit verification flag and tiny grid only; full configurations remain GPU-only. Verify training/evaluation data separation.

### Task 4: Deliver runnable notebook and documentation

**Files:** `object_grid_jepa/README.md`, `notebooks/object_grid_jepa_colab.ipynb`, `tools/package_object_jepa.py`, `tests/test_delivery.py`, `object_grid_jepa/outputs/` (generated artifacts).

- [x] Write failing checks for notebook syntax and bundle completeness/safe extraction; ensure all documented CLI commands parse.
- [x] Notebook: upload source zip; install; hardware check; geometry preview gate; pilot generation; memory benchmark;100-step smoke; A/B5000-step runs; evaluation and downloads. Offer Google Drive only as an explicit optional user choice.
- [x] Include incremental results, downloadable figures, source/config hash/version reports and checkpoints, exact commands, progress explanation and limitations. No placeholder/training-success claims.
- [x] Run all checks, get a fresh final review, fix important findings with regression tests, package verified source, and report what ran locally versus what requires Colab.

## Execution ledger

- Initial ruling: the repository has no commits and existing examples are all untracked. Use a new `codex/object-grid-jepa-pilot` branch in place rather than transplanting or staging the user's existing examples. Only this project's new code and approved plan/spec will be committed.
- Pre-flight: T1 GridConfig/manifest/cache -> T2 model/masks -> T3 training/evaluation -> T4 notebook. Shared definitions flow in that order; no parallel writers.
- Existing `.venv-maniskill` is reused only for CPU verification; add rtree/pytest/scikit-learn/notebook validation dependencies without changing existing examples.

## Completion evidence

- Task1 complete: deterministic shapes/splits, metric first-hit camera, coverage/visibility audit and inspected cube/can/bottle previews.
- Task2 complete: default4096-cell output `[1,4096,96]` forward/backward finite, teacher gradients absent, zero optimization steps in that correctness check.
- Task3 complete: tiny explicit CPU verification completed2 optimizer steps, validation/checkpointing and CLI resume without duplicate history; unit replay reproduces the next optimizer update exactly. Full pilot training/evaluation remains for the user's Colab runtime, as required by AGENTS.md.
- Task4 complete: notebook schema and Python cells validated; portable source extracted and all five CLI entry points worked; extracted bundle project tests passed. Final workspace suite:32 passed, including6 existing example tests.
- Fresh review: `2026-11-26-object-grid-jepa-review.md`; one regression-tested fix pass addressed all P1/P2 findings: nonfinite update/scaler safety; consistent autocast; label-independent deranged context; canonical dimensions; complete caches; artificial-mask/cosine/rank/resampling audits; recoverable histories; per-mode/group diagnostics; dataset audit export; verified notebook restart. CUDA execution remains unverified locally.
- Ruling: use the new feature branch in place in this initially unborn repository, preserving pre-existing untracked examples — no committed base existed to isolate — cost: no separate worktree, mitigated by only creating the new package/tests and narrowly staging files.
- Ruling: increase contiguous blocks from2-4 to2-8 cells and retry cap20->64 — original audit rejected50/50 can and50/50 bottle masks; wider blocks with20 retries still rejected4/50 can masks, while64 retries rejected0/50 per anchor family — cost: larger missing regions and modest sampler overhead; the30-70% surface-hiding requirement stays fixed.
- Evaluation budget choice: frozen probes use4 predeclared training/validation views per shape, primary test uses all24 interleaved views, and the known-shape diagnostic uses5 training objects per family with24 novel views. All are reported in results; no split or model inputs changed.
- No pilot success, CUDA fit or geometry reconstruction is claimed before the user runs Colab. No minors are deferred from the review.
