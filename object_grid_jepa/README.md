# Object-grid JEPA pilot

Learn spatially indexed latent features from complete object surface clouds,
then use the retained predictor on a single depth-camera partial cloud.
This is an implementation of the approved pilot design, inspired by I-JEPA,
Point-JEPA and SR-JEPA. It is not a reproduction of any one paper.

## Start in Colab

1. [Open the notebook in Colab](https://colab.research.google.com/github/kmylonas/3d-jepa/blob/main/notebooks/object_grid_jepa_colab.ipynb) and select a GPU runtime.
2. Run the first cell. It clones `https://github.com/kmylonas/3d-jepa.git` and installs the code; no ZIP upload is needed.
3. Run the notebook cell by cell: tests, hardware report, three-object preview,
   generated dataset, measured microbatch,100-step smoke, then A/B training.
4. Inspect rejection rates, target-group losses, fixed-cell variance and validation
   ratios. The subsequent evaluation reports controls and object-clustered intervals.
5. Download `object_grid_jepa_results.zip` using the final cell and return it to
   this chat. It contains checkpoints, source/data manifests, coverage audit,
   histories, hardware/config reports, plots, evaluation tables and the exact source Git commit.

The notebook detects GPU model, free/total VRAM and precision. It tries measured
forward/backward microbatches with headroom and accumulates to effective batch16.
It never silently reduces the grid/model. If microbatch1 cannot fit, it stops
with an explicit message. CUDA kernels and full training must be verified in
the user's actual runtime; local CPU verification does not establish GPU fit
or representation-learning success.

Drive saving is enabled by default (`USE_DRIVE=True`). Authorize the mount when
Colab prompts you. Checkpoints (including student, teacher, predictor and
optimizer state), logs, figures, reports, source revision and small dataset
manifest/audit files are saved under
`/content/drive/MyDrive/object_grid_jepa_pilot`. The final results ZIP is saved
there too. Point-cloud files, including preview clouds, are never copied to
Drive; the generated dataset remains under `/content/3d-jepa/artifacts/data`.
Set `USE_DRIVE=False` to keep all outputs temporary instead.

After runtime loss, regenerate the deterministic dataset before resuming.
Resume uses the same source, scientific config and data manifest; mismatches
are rejected. After a kernel
restart, rerun setup: it checks and reuses the same Git checkout without pulling
new code into an existing run. Edited tracked source is rejected. On a new
runtime, set `SOURCE_REF` to the commit recorded in `source_git_revision.json`
and choose the same persistent artifact location. `SOURCE_REF` accepts a branch,
tag or full commit SHA on the initial clone.

Generation renders 12,240 camera views using CPU raycasting; a GPU runtime does
not accelerate this renderer. Generation prints completed/generated/reused
view counts, current object/view, elapsed time and a measured render ETA, and
updates `DATA/generation_progress.json`. Completed NPZ files are reused when
the generation cell is rerun in the same runtime.

All dataset, preview, training and evaluation commands stream stdout/stderr
into the notebook and save timestamped logs under `ARTIFACTS/logs` (on Drive
by default). A 15-second heartbeat reports quiet but still-running commands;
it indicates liveness, not successful numerical progress. Training logs GPU
memory trials, updates/losses, validation and checkpoint saves. Interrupting
a command stops its child process. Keep the runtime alive to retain cached
data; resetting it discards the temporary dataset.

The notebook displays compact training summaries, preserving full JSON records
in the disk logs and `history.jsonl`. Validation shows separate block/baseline
and camera/baseline error ratios: below1 beats the training-only per-location
mean-feature predictor, above1 is worse. Variance and checkpoint eligibility
are shown separately; eligibility alone does not establish useful completion.
This formatting is in the notebook subprocess wrapper and does not change the
model, loss, optimizer, masking or checkpoint source hash. An already-running
cell continues using its existing display code; keep it running rather than
interrupting solely to change formatting.

## What is implemented

- 300 generated opaque watertight objects: boxes/cubes, plain can-like cylinders,
  and simple bottles. Metric sizes are preserved; source shape parameters are
  available only for generation/evaluation.
- Geometry-ID train/validation/test split 210/45/45. No views of a held-out
  geometry enter training. Known-object/new-view tests are labeled separately.
- 8,192 complete area-weighted points; calibrated 128² first-hit depth views;
  at most4,096 observed XYZ points, without duplicated padding points.
- Fixed `[-0.08,0.08]^3` metre workspace;16³ cells,1 cm width. Cameras never
  recenter the partial cloud using an unseen object centroid.
- Shared point MLP3->32->96 and per-cell max pooling; encoder4 blocks/96 channels,
  EMA teacher; predictor2 blocks/48 channels; fixed3D sine/cosine positions.
- Inference API: `model.infer([partial_xyz_tensor])`, returning `[B,4096,96]`.
  It does not accept a complete cloud, object label or hidden surface coordinates.
- Every query is a fixed grid address. No-sample teacher cells have zero content
  before positional embedding; the contextual teacher still defines their targets.
  No-sample cells are not solid occupancy or guaranteed free space.
- Block masks remove raw source points before online pooling. Camera mode encodes
  only observed point cells, omitting unknown cells. All grid cells are queried.
- Block-only versus50/50 block/camera examples. Surface/no-sample losses are
  balanced within each example before equal example weighting/accumulation.
- AdamW, warmup/cosine LR, EMA0.996->1, precision-aware scaling, finite-gradient
  guards, resumable checkpoints, deterministic validation and collapse guards.
- Evaluation: latent error/cosine; disjoint visible/hidden/mixed cell groups;
  held-out artificial masks; frozen family/canonical-dimension probes; per-cell
  mean and coordinate-only floors; voxel statistics; randomized predictor;
  label-independent shuffled context; representation variance/rank/resampling
  audits; and per-object bootstrap/paired differences.

Full rendering, dataset generation, training and evaluation are prepared for
Colab. Only small geometry examples, unit/integration checks, and a default-grid
forward/backward correctness check run locally. There is no trained pilot model
or learned geometry reconstruction in the delivered local artifacts.

## Local setup and commands

Use a Python>=3.10 environment; development checks additionally use pytest and
notebook schema validation. No ManiSkill/SAPIEN or Vulkan installation is needed.

```sh
python -m pip install -e '.[dev]'
python -m pytest tests
python -m object_grid_jepa.preview --output object_grid_jepa/outputs
python -m object_grid_jepa.runtime
python tools/package_object_jepa.py
```

The optional source archive builder whitelists this project's source, tests, notebook and design;
it excludes other workspace examples, local environments, datasets and weights.
The zip includes file checksums and a sidecar SHA256. Upload extraction validates
checksums, paths and size. The GitHub-backed notebook does not require this archive.

GPU commands after setup:

```sh
python -m object_grid_jepa.data --output artifacts/data
python -m object_grid_jepa.train --data artifacts/data --output artifacts/runs/smoke --condition mixed --steps 100 --smoke --validate-every 100
python -m object_grid_jepa.train --data artifacts/data --output artifacts/runs/block --condition block
python -m object_grid_jepa.train --data artifacts/data --output artifacts/runs/mixed --condition mixed
python -m object_grid_jepa.evaluate --data artifacts/data --checkpoint artifacts/runs/mixed/best.pt --output artifacts/runs/mixed/evaluation
```

Add `--resume` to the same training command after interruption. Checkpoints are
saved every250 updates by default, plus the final step. History is reconciled to
the checkpoint boundary, including interrupted/truncated trailing lines.

## Interpreting results

`best.pt` means eligible under the variance/validation rule, not proven useful.
An early model can still be much worse than the per-cell mean baseline. Selection
ratios below1 indicate lower feature error than that baseline; feature losses
from separately learned A/B teacher spaces are not directly comparable.

Read family/dimension probes against matched simple controls and inspect the
paired accuracy/MAE differences. A probe can recover global semantic information
without showing precise back-surface geometry. The later separate decoder is
intentionally not part of this pilot. Repeat seeds1/2 before making a robust
scientific claim; the first notebook pair uses seed0 only.

Visibility colors refer to grid centers, not entire cells. Reference mesh rays
partition surface cells into fully visible, fully hidden and mixed groups only
for offline scoring. This privileged geometry never chooses inference queries.

The initial mask proposal's2-4 cm blocks rejected every audited can/bottle mask.
The implemented range is2-8 cm with64 retries, preserving30-70% surface hiding
and at least4 visible surface cells. The anchor audit rejected0/50 trials in each
family after this change. Full-run empirical fractions, volumes and per-mode
rejection rates remain in the history, so dataset-wide behavior can be checked.

See the approved design in `docs/superpowers/specs/2026-11-26-object-grid-jepa-pilot-design.md`
for full details. Realistic meshes, arbitrary object poses, occluders, noisy depth,
finer/sparse encoders and a geometry decoder are later experiments.
