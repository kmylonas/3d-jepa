# Object-grid JEPA: pilot design and experiment plan

Date: 2026-11-26. Status: approved for implementation by the user's "Ok let's do it". Local work remains CPU-friendly; bulk generation/training/evaluation is delivered for the user to run in Colab.

## Objective and decisions

Learn an object-shape prior by predicting full-cloud teacher features from incomplete point clouds. At inference, retain the predictor and query a fixed spatial grid from a single calibrated simulated depth view. Test whether predictions contain object-dependent information about unseen regions beyond coordinate and population-average priors.

User decisions: generated shapes first; complete surface clouds supply training references; online/context encoder plus predictor and EMA teacher; fixed 3D grid; spatial-block and camera-visibility masking are candidates; a separate geometry decoder comes later. The architecture, dimensions, dataset counts and schedules below are proposed implementation choices, not claims that the cited papers use this exact pipeline.

V0 is object-only and static: no robot, actions, dynamics, real camera, segmentation system, external foundation teacher, or point-reconstruction loss. Existing `prototype/`, `maniskill_preview/`, and `camera_basics/` remain separate examples.

## Approaches and recommendation

1. **Recommended: small dense grid with point-based cell embeddings.** A shared PointNet-style MLP pools XYZ inside each cell; a small Transformer contextualizes tokens. Every cell has a teacher token, including cells without surface samples. This provides a defined target for arbitrary fixed-grid queries and uses ordinary PyTorch.
2. **Later: sparse PTv3.** More directly resembles SR-JEPA and scales better to detailed scenes, but adds sparse multiscale mapping and requires a separate policy for querying cells without input points. It is unnecessary for the first isolated-object test.

Use approach 1 for the proposed pilot. It preserves continuous within-cell geometry; it does not turn every surface into solid voxel blocks. The dense attention cost is deliberately bounded and must be profiled on Colab before the training schedule runs.

## Dataset: ProceduralObjects-v0

### Geometry

Generate 300 opaque, closed, watertight meshes: 100 per family.

| Family | Proposed dimensions and parameters |
|---|---|
| Boxes | Cubes with 40-80 mm sides plus cuboids with horizontal edges 40-80 mm and height 40-125 mm. Include a 40 mm cube anchor. |
| Can-like cylinders | Diameter 40-70 mm; height 40-125 mm. Include a 66 mm diameter, 122 mm high anchor. Plain cylinders initially; rims and pull tabs later. |
| Simple bottles | Body diameter 40-70 mm; total height 60-125 mm; shoulder begins at 60-75% of total height; neck diameter 40-65% of body diameter. Closed surface of revolution. |

Use deterministic parameter generation, store exact dimensions and mesh hashes, and reject duplicate geometries. Dimensions overlap between families; include a dimensions-only classification baseline to measure remaining size shortcuts. Labels and dimensions are for evaluation only.

One object occupies a known fixture workspace. Upright objects have random yaw and independent translation jitter of at most 5 mm per axis about the workspace center. V0 draws one deterministic placement per mesh and uses that placement for all its camera views. Centering/placement happens during scene generation, not by recentering a partial cloud using its complete-object centroid at inference. Preserve metric dimensions; no independent unit-sphere normalization of objects or partial clouds. Reject any placement outside the fixed workspace.

### Splits and views

- Split by mesh/shape-parameter ID before sampling clouds or views: 70 train, 15 validation, 15 test per family; totals 210/45/45. All samplings, poses and cameras of a held-out shape remain in its split.
- Also reserve a novel-view-only diagnostic on known training shapes, explicitly separate from the primary unseen-shape test.
- Precompute 24 training camera poses: azimuths 0,30,...,330 degrees and elevations 25/50 degrees. Evaluation uses 24 interleaved poses: azimuths 15,45,...,345 and elevations 35/60 degrees. Radius 0.35 m; cameras look at the fixed workspace center. Ensure the full workspace fits in view.
- Full clouds: 8,192 area-weighted surface samples per mesh/placement; fixed local samples transformed to world coordinates. Audit cell coverage against a denser sampling so teacher no-sample tokens are not predominantly sampling holes.
- Partial clouds: first-hit mesh raycasts from a calibrated 128x128 pinhole depth camera, then back-project valid depths into the same world frame. Use optical-axis Z-depth; 60-degree horizontal/vertical FOV, `fx=fy=64/tan(30 degrees)`, `cx=cy=63.5` with integer pixel centers, near/far 0.05/1 m. Keep at most 4,096 points, selected deterministically without duplication; preserve a validity mask if batching requires padding. Never expose padding as real XYZ points.
- Rendering implementation: use Trimesh mesh raycasting with a CPU spatial index for first intersections, batched on Colab for bulk generation. This static pilot does not require physics or a Vulkan/GPU renderer. A SAPIEN image can be an optional visual cross-check, not a required second generation path. Use the same mesh for full surface sampling and raycasting, with double-sided surface intersections and the nearest positive hit.
- The view is an isolated object against background. No table or robot points enter model input. If images include a background, retain its depth only for visibility analysis; crop XYZ by the same fixed workspace bounds.
- Store full and partial XYZ, mesh/shape/placement/view IDs, seed, K, T_world_from_camera, T_camera_from_world, depth validity, dimensions, and split manifest. Class/mesh connectivity/dimensions/poses are not encoder inputs. Full references remain available offline for evaluation, never for selecting inference queries.

Larger-scale rendering, sampling, training and evaluation run in a runnable Colab notebook that detects GPU model, total/free VRAM and precision support. Local work is small CPU geometry checks and visual inspection. The dataset manifest and examples must pass inspection before bulk generation.

## Fixed grid and cell embeddings

- Fixed world volume: `[-0.08,0.08]^3` metres, a 16 cm cube.
- Proposed v0 grid: 16x16x16 cells, 1 cm width, 4,096 fixed addresses. A 40 mm cube spans four nominal cell widths, with actual touched cells depending on yaw/alignment.
- A grid cell is a spatial patch address. A vector can retain structure finer than its cell width through continuous point offsets; v0 makes no millimetre-accuracy claim.
- For each point, use its XYZ offset from its cell center, divided by the globally fixed cell width. Shared MLP `3 -> 32 -> 96`, GELU, then max-pool inside the cell. No neighborhood operation crosses into another cell before masking.
- A full-cloud cell with no samples receives a fixed zero content vector before positional embedding. This means **no sampled surface**, not known free volume; it can lie inside an object. No solid occupancy is inferred from absence of surface samples.
- The full teacher processes all 4,096 cell tokens. Its self-attention makes a target feature defined at every cell, including no-sample cells. This dense extension is our design choice, not SR-JEPA's occupied-region objective.
- In block mode, the student processes unmasked cells, including their no-sample content tokens. Remove masked cells and all their points before the online encoder. A hidden cell is absent, rather than falsely represented as observed empty.
- In camera mode, the student processes only cells with observed camera points, using only those points. No-sample cells are omitted, since a partial cloud does not establish their contents. Surface-containing cells may themselves be only partly observed.

Dense teacher background targets are a risk: loss sampling/weighting and evaluation must prevent no-sample cells from dominating, and verify contextual dependence at fixed addresses.

## Architecture and positional encoding

| Component | Proposed configuration |
|---|---|
| Student/context | Cell MLP + 4 Transformer encoder blocks; width 96, 4 heads, MLP ratio 4, pre-LayerNorm, no stochastic depth initially |
| Teacher | Same tokenizer/encoder, initialized from student, evaluation mode, stopped gradient; EMA update after optimizer step |
| Predictor | Project context 96->48; concatenate positional mask queries; 2 Transformer blocks, width 48, 4 heads, ratio 4; linear output 48->96 |
| Queries | One learned shared mask-content vector plus the positional embedding of each fixed grid address |
| Output | One 96-dimensional predicted latent per requested cell; full-grid output is 16x16x16x96 |

Always issue all 4,096 grid queries in the pilot, in both training conditions and at inference. Predictor context tokens and query tokens have distinct roles even where they share an address. Only the losses for the defined target set contribute. This keeps inference addressing independent of hidden shape and also predicts the full feature of camera-observed cells whose contents may be incomplete.

Use ordinary PyTorch scaled-dot-product attention. Size the microbatch only after a forward/backward memory benchmark on detected Colab hardware. Gradient accumulation targets effective batch 16. Mixed precision: bf16 when supported, otherwise fp16 with a gradient scaler, otherwise float32. Hardware detection must not silently change grid resolution, point budgets, shapes or evaluation definitions; if microbatch 1 does not fit, report and revise the design explicitly.

Use fixed separable 3D sine/cosine absolute positional encodings. Concatenate equal x/y/z encodings: 32 channels per axis for the 96-wide encoder, 16 per axis for the 48-wide predictor. Feed dimensionless fixed-grid center coordinates `(i+0.5,j+0.5,k+0.5)` to the usual 1D sine/cosine frequencies on each axis. Metric units remain recoverable from the fixed origin/cell width. Add positional embeddings to encoder input tokens and to projected context/mask tokens inside the predictor. No learned positional table or RoPE is needed for v0.

Literature distinction: I-JEPA's official implementation uses fixed 2D sine/cosine embeddings; extending this by concatenating a third axis is our proposal. Point-JEPA forms positional conditions from target patch center coordinates. SR-JEPA uses grid-addressed native spatial coordinates and sparse predictor mask locations. Do not describe these as identical architectures.

## Query locations and visibility

Query generation is simply enumerating every grid center. It uses neither ground-truth hidden surface locations nor an object-specific full-cloud bounding box. No visibility filter is needed for the first pilot to produce queries.

For analysis, obtain visibility from the calibrated depth view. For a grid center q, transform it with `T_camera_from_world`, project with K, and compare optical-axis depth z(q) to the valid measured pixel depth d:

- behind camera, outside image/frustum, or invalid/no depth: unobserved; not certified free;
- `z(q) < d - epsilon`: free along that measured ray, subject to sampling/model error;
- `abs(z(q)-d) <= epsilon`: near an observed surface;
- `z(q) > d + epsilon`: behind the first observed surface, so unobserved/occluded along that ray.

Start with epsilon 2 mm for ideal simulated depth. Report this as a **cell-center** classification; it is not proof that the whole 1 cm cell has the same status. In particular, an observed front-face point and an unobserved back-face point can share a cell. Therefore never discard cell predictions merely because the center looks free or a visible point falls inside it. V0 predicts every cell; use conservative visibility/unknown labels for displays and analysis only.

Training and offline evaluation can additionally label actual full-cloud samples using continuous raycasts from the camera to each sample: visible if the first positive mesh intersection along that ray agrees with the sample range within 0.5 mm, otherwise hidden. This reference check avoids assigning raster-pixel boundary errors to geometry completion. These privileged labels are computed for scoring only; they never alter inference query positions or student input.

Partition surface-containing cells into three disjoint scoring groups: fully visible (all reference samples visible), fully hidden (all hidden), and mixed (both visible and hidden samples). Report each once with equal weight per cell within its group. No-sample teacher cells are a fourth group, with center-visibility labels reported separately. Do not double-count mixed cells as both visible and hidden or interpret predicting a mixed cell's one vector as separate front/back reconstructions.

## Training versus inference

| Item | Training | Inference from one camera |
|---|---|---|
| Student input | Full cloud with block points removed, or camera-visible partial cloud | Camera-visible partial cloud only |
| Teacher | Complete sampled cloud, all grid cells; stopped-gradient targets | Not required for inference |
| Predictor | Context features + identical full-grid query addresses | Same predictor and queries |
| Camera calibration | Constructs partial clouds and visibility diagnostics | Same role; not supplied as a learned feature channel |
| Full geometry/class/dimensions | Reference construction, split controls and evaluation only | Unavailable to prediction; permitted only in offline scoring |
| Geometry decoder | Absent | Absent until the later decoder stage |

Run A: contiguous spatial-block masking only. Each example draws 1-3 boxes of side 2-8 cells, retries up to 64 times, and accepts when 30-70% of full-cloud surface-containing cells are hidden and at least 4 surface cells remain visible. The draft's 2-4-cell cap was revised during implementation after rejecting 50/50 can and 50/50 bottle trials; it would have excluded those families from block training. The wider range still rejected4/50 can trials with20 retries, so64 retries are used. If no acceptable mask is found, skip and log it; do not leak masked content to rescue the sample. Report the empirical mask size/fraction distribution and skip rate. Set a 5% skip-rate warning requiring inspection rather than silent acceptance of a different distribution.

Run B: same model, initial seed and budget, with 50% block examples and 50% camera-visible examples. Camera mode excludes all hidden points before any online point grouping/pooling. Selected camera views must yield at least 128 valid object points; otherwise skip/log. The teacher always receives the full cloud. Only the masking/input condition changes between A and B.

In block mode, target set M consists of grid cells in the removed spatial boxes. In camera mode, target set M is the full grid, so partially observed surface cells also receive a full-context teacher target. Using all cells does not introduce occupancy labels as input.

Within each example's M, form S = cells containing full-cloud surface samples, E = cells with no full-cloud samples. Use `0.5*mean(SmoothL1_S) + 0.5*mean(SmoothL1_E)` after per-token LayerNorm of teacher targets, beta=1. If one set is empty, use the mean of the nonempty set. Then average these scalar example losses with equal example weights across the effective batch; do not concatenate target cells across examples. This preserves the intended 50/50 block/camera example mixture despite unequal target counts. Scale accumulation by the actual number of examples in the effective batch, including a final shorter batch. Report both losses and counts separately; target balancing uses full training references, never inference filtering. Empty-cell contextual features are still learned latent targets, not occupancy/signed-distance labels.

Optimizer default: AdamW, learning rate 3e-4 at effective batch 16, betas (0.9,0.95), weight decay 0.04, gradient norm clip 1. Warm up for 250 optimizer steps, cosine decay to 3e-6. EMA momentum rises linearly 0.996->1 over training; update teacher tokenizer/encoder only after each optimizer step, not each accumulation microstep. Both student and predictor receive gradients; teacher does not. Monitor skipped/nonfinite optimizer steps.

Budget: first a 100-step smoke check on 12 training shapes, then 5,000 optimizer steps per A/B run on the pilot dataset. Evaluate every 250 steps on fixed validation shape/view/mask manifests. Choose checkpoints by validation score only; never inspect test metrics for checkpoint selection. Save model, optimizer, scaler, EMA, scheduler, RNG, step, config and manifest hashes. Perform the initial pair with seed 0; repeat seeds 1 and 2 before claiming a robust benefit. If the limited budget is insufficient, report that rather than interpreting it as evidence that JEPA cannot work.

Checkpoint selection rule, shared by A and B: at each validation checkpoint, stream full-teacher features over a fixed training-only reference manifest and compute the mean normalized teacher feature for each grid address. On fixed validation examples, calculate the candidate's balanced example loss and the corresponding per-address-mean baseline loss separately for block and camera inputs. Define `R_block = L_model_block / L_mean_block`, `R_camera = L_model_camera / L_mean_camera`, and select the lowest `0.5*(R_block+R_camera)`. Reduce each condition by example, then by shape ID so additional views of one shape do not overweight it. Camera validation is permitted for both models, including A, but never produces training gradients.

Disqualify nonfinite checkpoints or ratios whose baseline denominator is below 1e-8. Also measure `V = mean_cell,channel Var_shape(normalized teacher feature)` on a fixed 30-shape training audit set, 10 per family, and require `V >= max(0.1*V_initial, 1e-6)`. This is a proposed collapse guard, not a literature-calibrated threshold; inspect its initial value before training and report its history. Use lower camera ratio, then earlier step as tie-breaks. If no checkpoint is eligible, report the run as collapsed/inconclusive and do not choose a low-loss collapsed model. Within-model ratios support checkpoint selection; cross-model conclusions still use common-label readouts and controls, not incomparable raw latent losses.

## Evaluation and decision criteria

Primary test: unseen shape IDs, held-out camera poses. Secondary: new views of known training shapes. An idealized artificial-mask held-out test separates ordinary masked prediction from the camera transfer problem. Never call a new view of a training mesh an unseen-object result.

1. Within each trained model, compare predicted versus full-teacher latents at matching fixed addresses. Report normalized error/cosine similarity separately for surface/no-sample targets and camera-hidden/visible reference-surface subsets. Do not rank A versus B using raw losses alone: their learned target spaces differ.
2. Fit small linear family and dimension probes using training-split latent readouts only, tune on validation, and evaluate frozen predictions on test. Use mean pooling over the same full-grid query addresses for v0 to avoid a ground-truth-selected silhouette entering a probe. Also report a geometry-specific surface-cell probe only as an optional later diagnostic; it is not a pretraining objective. Class/dimension readout from contextual empty-region latents may reflect global semantic propagation and is not proof of spatially precise completion.
3. Required controls: training-set mean teacher feature per cell; query-coordinate-only predictor fitted to the same frozen teacher targets; count/centroid/covariance voxel-statistic baseline; randomized predictor with the trained encoder retained; shuffled visible context while query coordinates stay fixed. Match probe family, data, pooling and tuning budget. Fit any baseline statistics using the training split only.
4. Collapse/shortcut audits: teacher/student channel variance at fixed cell addresses across different objects, not merely variance across positional embeddings; covariance/effective rank; per-family results; sensitivity to context swaps; and coordinate-only floors. Low loss alone is not a pass. Sampling independent point sets of the same shape must not cause catastrophic feature changes.

For a completion claim, the learned pathway must beat query-only/mean-target controls on held-out targets, and frozen prediction readouts must retain object information beyond matched simple controls. Differences should be repeatable across seeds; bootstrap uncertainty by object ID, keeping that object's views together. Report negative or ambiguous results directly. A feature improvement without geometry decoding supports a latent-prior result, not exact surface reconstruction.

The later separate decoder will be trained on frozen representations with a separately documented train/validation/test protocol. It can visualize inferred surface presence/distance or points. It is excluded from v0's JEPA optimization.

## Milestones and deliverables

1. **Geometry/visibility contract.** Three anchor meshes, full clouds, single-view depth clouds, and one fixed grid; save side-by-side views and a colored center-visibility slice. Verify units, back-projection, hidden surfaces, and no dependence of query addresses on object shape. Inspect a 4 cm cube before bulk generation.
2. **Dataset.** Generate the 300-shape manifest and cached clouds/views on Colab. Deliver split/duplicate/coverage audits and representative views for all three families.
3. **Model smoke test.** Trace XYZ->cell content->position->student/teacher->query->prediction shapes. Check removed points cannot influence online pooling, queries for every cell work, teacher has no gradient, EMA updates correctly, and empty/unknown are distinct. Benchmark memory and run 100 steps with collapse diagnostics.
4. **Pilot A/B.** Run block-only and mixed masking with matched budgets. Deliver resumable checkpoints, training/validation curves, context-swap controls and a compact result table.
5. **Readout decision.** Frozen probes and all required controls; inspect case studies, report uncertainty and decide whether to train the separate decoder, expand the data, or revise the objective.

Increase difficulty one axis at a time after the pilot: realistic meshes such as selected YCB assets; more shape diversity and fine detail; arbitrary poses/locations; noisy/real depth; multiple objects/external occluders; higher resolution/sparse PTv3. Do not simultaneously change grid, inputs, mask distribution and dataset when attributing a result.

Proposed future implementation files under `object_grid_jepa/`: `config.py`, `data/meshes.py`, `data/views.py`, `data/manifest.py`, `geometry/grid.py`, `geometry/visibility.py`, `model/tokenizer.py`, `model/jepa.py`, `train.py`, `evaluate.py`, tests of geometry/visibility/masking/EMA, and a runnable Colab notebook. This is a design/file map, not implementation started in this planning turn.

## Sources

- [I-JEPA paper](https://arxiv.org/abs/2301.08243).
- [Official I-JEPA positional embedding and predictor implementation](https://github.com/facebookresearch/ijepa/blob/main/src/models/vision_transformer.py).
- [Point-JEPA, architecture and target positions](https://arxiv.org/html/2404.16432v6#S3).
- [SR-JEPA, occupied-region training and supplied-location evaluation](https://arxiv.org/html/2608.05774v1#S3).
- [Official YCB data and mesh availability](https://ycb-benchmarks.s3.amazonaws.com/index.html), a later dataset stage rather than the generated-shape pilot.
