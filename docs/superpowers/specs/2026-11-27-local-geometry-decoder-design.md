# Local geometry decoder: approved design

Approved in conversation on 2026-11-27: use local cell latents only; clarify
occupancy/query coordinates and the teacher's offline role; visualize original,
visible input and reconstructed surfaces; user then requested implementation.

## Experiment

Freeze the saved mixed JEPA (student, predictor and EMA teacher). Train only a
shared local MLP on complete-cloud teacher features and inside/outside geometry
labels. At each query coordinate, use exactly its containing cell's latent,
continuous within-cell offset and cell-center coordinates. No global pooling,
neighbor attention, point-cloud input, shape labels or shape parameters enter
the decoder. Architecture: three 128-unit ReLU layers and one occupancy logit.

The archived watertight solids define occupancy, not presence of surface samples.
The initial source of labels is the exact procedural solid, including its
64-sided polygonal radial cross-section; compare this oracle with the archived
triangle mesh. Query points are selected independently of hidden geometry at
inference. Train queries mix uniform workspace points and noisy surface points.

Use the original geometry-ID split. Cache frozen teacher features and geometry
queries locally; train on training objects and select by fixed validation BCE.
Defaults: 3,000 updates, four objects x1,024 queries/update, validation every100,
AdamW, float32 decoder arithmetic. Use current hardware detection/autocast for
frozen JEPA extraction, without reducing its scientific configuration.

Apply the same frozen decoder to teacher-reference features, predictor outputs,
training-only per-cell mean teacher features, wrong-object context and same-family
wrong-object context. The teacher reconstruction is a privileged reference only.
Actual inference accepts partial XYZ and fixed query coordinates, never full
clouds or meshes. Initial implementation is teacher-trained transfer; a separately
fitted decoder on predictor features is a later diagnostic if transfer fails.

## Assessment and visual output

Primary test: all45 held-out objects, four predeclared camera views per object.
Optional24-view mode. Evaluate full-volume and strict behind-depth-region IoU,
full surface distances/F-score and hidden-surface completeness/error in mm.
Report empty/degenerate reconstructions explicitly and penalize them rather
than silently omitting failures. Aggregate per object with bootstrap intervals.
Use each model's fixed local features and the same decoder for all transfer
controls. These controls test alignment/geometry transfer, not a matched-decoder
information-content comparison of random feature bases.

Decode a dense fixed64^3 query lattice in memory-bounded chunks and extract
the probability0.5 isosurface with marching cubes. Predetermine two test objects
per family and one camera each for comparison figures: complete ground truth,
camera partial, teacher-reference decode, predicted decode, overlay and an error
heatmap. Include an opposing viewpoint to reveal the unseen back. Ground-truth
geometry is used only for supervision/scoring/display, never predictor inputs.

## Delivery and limits

Create a separate GitHub-backed Colab notebook. Restore the existing dataset ZIP
without regenerating its manifest, and recover mixed/best.pt from the saved
results ZIP. Cache/labels/features stay in temporary runtime storage. Save decoder
weights, resume state, configuration/source hashes, reports, reconstructed meshes,
figures and logs to Drive. Detect the runtime hardware before expensive work;
no GPU or VRAM model assumptions. Local work is limited to CPU-friendly tests,
small analytic/mesh comparisons and an explicitly tagged tiny integration check.
Do not claim a trained decoder or successful reconstruction before the GPU run.

Keep legacy root JEPA Python files byte-for-byte unchanged so the existing
checkpoint source hash stays valid. New code lives under object_grid_jepa/decoding.
Use SHA/config/data checks to refuse stale decoder caches or incompatible resume.

