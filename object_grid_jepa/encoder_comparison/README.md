# What does JEPA training add to geometry readout?

[Open the matched encoder comparison Colab](https://colab.research.google.com/github/kmylonas/3d-jepa/blob/main/notebooks/object_grid_jepa_encoder_comparison_colab.ipynb).
Use a GPU runtime and the same dataset/original-pilot ZIPs already on Drive.
The shared restore adapter expects the original archive with both mixed/best.pt
and mixed/last.pt; only final last.pt supplies pretrained student weights.

Two arms: frozen JEPA-trained final student and frozen untrained Encoder of the
same architecture, initialized with the original run seed. Encoder is the first
component initialized in GridJEPA, so this recreates its original student weights.
No pretrained parameters are copied to the random arm. Fixed positional embeddings,
all-grid token selection, point inputs and per-cell normalization are identical.
Both geometry heads are trained separately on their own full-cloud features.
Do not feed random features through the JEPA head: that tests basis alignment.

Each head uses3x128 hidden units, identical initial weights (seed17), the exact
same cached queries/occupancy labels and sampled object/query index sequence,
3000 updates,4x1024 queries/update, AdamW and full-cloud validation every100.
Each picks its own minimum validation-BCE checkpoint. Both complete the same
budget before assessment. The prior trained head is refitted under the same
runtime as the random head; there is no JEPA retraining or dataset generation.

One shared cache stores two feature arrays plus one query and label array per
object. Source, configuration, numerical extraction signature, content checksums,
encoder state fingerprints and decoder initialization hashes bind the comparison.
Resume restores each head's optimizer/RNG independently. The random encoder
state, seed and architecture are exported with results for reproducibility.

Evaluate both heads on full and camera-partial inputs using the same45 held-out
objects and four predeclared camera views (optional24),64³ query lattice, true
surface samples, occupancy labels and visibility masks. Missing surfaces incur
workspace-diagonal error and zero F-score. IoU with empty union is undefined and
paired valid/undefined counts are explicit. No full geometry enters partial
features; the original dense-grid diagnostic includes zero-content positional
tokens at no-sample cells, unlike JEPA's observed-token camera context.

Report full/hidden IoU, surface distance/F-score and camera-hidden completeness.
Positive paired gains favor JEPA: JEPA-minus-random for overlap/F-score and
random-minus-JEPA for distance errors. Bootstrap geometry IDs after matching
views and averaging within object. These intervals are conditional on this one
encoder/head initialization and do not measure seed variability. Full-cloud
retention and hidden-region completion answer different questions; evaluate both.
Both readouts use supervised geometry targets, although JEPA pretraining was
self-supervised. A small gap only limits the pretraining benefit established by
this architecture, dataset and decoder; it does not establish universal equality.

Figures use fixed IDs (two per family) with GT/JEPA/random columns, front/back
rows, separate full/partial inputs and shared physical scales. The random encoder
is untrained, not its decoder. Meshes/PNG digests are checked before reusing cases.

Caches/data stay temporary in Colab. Checkpoints, random encoder, metrics, paired
gains, figures, meshes, provenance and live logs save to
`MyDrive/object_grid_jepa_encoder_comparison`. Earlier experiment folders and
all old source-bound Python files remain unchanged. Full extraction/training/
assessment requires a detected CUDA runtime; precision adapts to the hardware.
Local verification uses tiny4³ models, two decoder steps and8³ assessment only.

Rebuild notebook: `python -m tools.build_encoder_comparison_notebook`.

Validation selection is bound to a per-head checkpoint digest, selected step and
validation minimum. Each saved case carries its protocol hash and a digest of
metrics plus artifact fingerprints; foreign or edited cases are recomputed.
Absolute full/hidden F-scores are in results.json; the displayed report currently
shows their paired gains. Showing absolute F-scores in the Markdown table is deferred.
