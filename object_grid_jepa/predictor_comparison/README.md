# Frozen encoder and predictor geometry pathways

[Open in Colab](https://colab.research.google.com/github/kmylonas/3d-jepa/blob/main/notebooks/object_grid_jepa_predictor_comparison_colab.ipynb)

This extension asks whether the trained predictor improves decodable geometry,
particularly behind the visible surface, beyond the frozen trained encoder.
Three separate occupancy decoders are trained on full-cloud features:

| Arm | Frozen feature path | Geometry decoder |
|---|---|---|
| jepa | Final trained student encoder | Fitted independently |
| random | Same encoder architecture, original initialization seed | Fitted independently |
| predictor | Final trained student encoder + trained JEPA predictor | Fitted independently |

No EMA teacher forward, fine-tuning, JEPA retraining, or new dataset generation.
The decoder takes a local cell latent and query offset, predicting occupancy at
continuous positions. Marching cubes extracts the 0.5 surface. The predictor is
queried at every fixed cell, using only the supplied full or partial XYZ.

## Matched training and honest scope

Each decoder uses three128-unit layers, seed17, AdamW, 3000 updates and four
objects by1024 occupancy queries per update. All heads start from identical
weights and share the exact object/query schedule, coordinates and solid labels.
Full-cloud validation every100 updates chooses each arm's own lowest-BCE head.
Features remain frozen. Both full and partial evaluation use that head unchanged.

Encoder-only paths include every grid cell, with zero point content plus position
at no-sample cells. The predictor uses original GridJEPA.infer, selecting observed
surface cells for student context, then predicting at all grid locations. This is
a **pathway comparison**: it does not isolate predictor layers from context-policy
effects. Encoder-only features keep layer normalization; predictor features are
raw outputs in their trained feature space. Full-to-partial shift affects every
head because none trains on camera partials. Only one encoder/head seed is tested.

## Evaluation

The same45 held-out objects, four fixed views, 64-cubed query lattice and true
surface samples are used for all arms. Full and camera-hidden IoU, surface error,
hidden completeness, full F-score and hidden F-score are reported. Hidden regions
are defined using the reference camera even for full-input rows. Ground truth
and depth are used for scoring, never supplied to model inference.

Paired contrasts are jepa_vs_random, predictor_vs_jepa and predictor_vs_random.
Positive always favors the first pathway: candidate minus baseline for IoU and
F-score; baseline minus candidate for distance. Bootstrap intervals average each
object's views before resampling geometry IDs, and do not cover training seeds.
Empty surfaces receive explicit workspace-diagonal errors and zero F-score;
undefined overlaps and valid pair counts are explicit.

Two fixed test objects per family show ground truth and all three predictions in
matching front/back views, separately for full and partial input. Scales match.
All three geometry decoders have been trained; only the random encoder is untrained.

## Run and resume

Select a Colab GPU runtime. Hardware/native precision is detected. Single-object
extraction and chunked decoder queries bound memory without changing the model.
The input paths are editable in the Drive cell: use the existing dataset ZIP and
original pilot results ZIP containing completed mixed/last.pt and mixed/best.pt.
The final checkpoint supplies both the trained student and predictor.

Checkout: /content/3d-jepa-predictor-comparison.
Outputs: MyDrive/object_grid_jepa_predictor_comparison.
Dataset, full/partial features and supervision caches stay temporary. Drive gets
all three fitted heads, random encoder/seed, manifests, resume state, logs, meshes,
figures and reports; no dataset. Logs stream live and heartbeat while quiet.

On resume pin SOURCE_REF to the recorded commit and retain the same numerical
runtime; checkpoints reject changed feature/runtime/source identities. Separate
100-update smoke runs precede fresh main heads. All three main budgets must
finish before evaluation. Validation-selection records, requested training budget/configuration, geometry-library
versions and mesh/figure/case checksums are verified before reuse. Results export excludes dataset/features.
Old experiment packages remain byte-identical for checkpoint compatibility.

CPU verification uses only tiny fixtures; scientific extraction/training and
assessment require a GPU runtime. Run `.venv-maniskill/bin/python -m pytest tests -q`
for local checks. Return the results ZIP or output-filled notebook for analysis.
