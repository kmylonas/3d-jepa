# Local geometry readout for the frozen mixed JEPA

Open [the separate decoder Colab notebook](https://colab.research.google.com/github/kmylonas/3d-jepa/blob/main/notebooks/object_grid_jepa_decoder_colab.ipynb).
Use a GPU runtime and edit the two existing archive paths in its Drive cell.
It restores `object_grid_jepa_dataset.zip` and `runs/mixed/best.pt` from
`object_grid_jepa_results.zip`. There is no original JEPA retraining or dataset
regeneration. The archive manifest/splits remain intact.

A shared three-layer128-unit MLP receives one cell feature, the continuous query
offset within that cell, and its fixed cell-center coordinates. It returns an
occupancy probability: whether that query coordinate is inside the enclosed
object. It receives no neighboring features, global pooled vector, raw points,
class or object dimensions. Context already encoded inside each JEPA feature
remains available, as intended. Solid interior is different from the old
"no surface samples in this cell" condition.

Train only the decoder on frozen, layer-normalized full-cloud teacher features:
3,000 updates, four objects x1,024 queries/update, AdamW, float32. Cached queries
are50% uniform workspace and50% noisy surface. The exact polygonal procedural
solid defines labels; tests compare against mesh containment. Training uses210
objects; fixed45-object validation BCE selects the checkpoint. Teacher, student
and predictor parameters remain frozen.

At test, the same decoder reads predicted cell features from partial XYZ. Query
locations come from a fixed dense64³ lattice, independently of unknown surfaces.
Marching cubes extracts the0.5 isosurface. This is a **teacher-trained transfer
experiment**. Poor prediction surfaces with a strong teacher reference can
reflect prediction error or feature alignment; do not conclude the features
contain no geometry without the later separately fitted predictor decoder.

Controls use the same decoder and queries: privileged full-cloud teacher,
predicted features, per-cell mean teacher features computed on training objects,
wrong-object partial context, and wrong same-family context. Donors are fixed
ID derangements; the latter control is unavailable for singleton-family test
fixtures. No teacher/full geometry enters partial inference.

All45 held-out objects and four predeclared camera views (indices0,6,12,18 of
the archived24-view schedule) are evaluated. Optional24-view mode needs a separate
output folder. Full-volume IoU, behind-measured-depth IoU, symmetric surface
error,2mm F-score and occluded-surface completeness are reported. Invalid rays
remain unknown; no-hit rays do not prove free volume. Surface errors are in mm.
Objects are the bootstrap unit, with views averaged per object. Empty union IoU
is undefined with explicit valid-case counts. Empty/full/degenerate fields incur
the workspace-diagonal surface penalty and zero F-score. Failure counts stay
in the report denominator. Behind-depth is a volume ROI, while hidden true
surface uses exact visibility rays to the ground-truth mesh for scoring only.

Figures are chosen before reconstruction: first two test IDs per family, first
assessment view. Panels show complete mesh, camera input, teacher reference,
predicted back view, true/predicted overlay, and surface-error heatmap. Gold
points highlight occluded truth. All coordinates/scales match.

Dataset, features, labels and predictor feature caches stay in temporary Colab
storage. Decoder checkpoints/optimizer/RNG, provenance, reports, meshes, figures
and live logs are written to `MyDrive/object_grid_jepa_decoder`. Download
`object_grid_jepa_decoder_results.zip` at the end. Restarting requires restoring
the archives and rebuilding local features, then the same decoder source/config
resumes. Per-record content hashes bind the exact frozen feature values to each
checkpoint. Incompatible source/data/checkpoints/caches are refused; changing
GPU, AMP precision or numerical extraction runtime can require a new decoder
output folder. Existing Drive provenance is checked before writing. The notebook
uses its own `/content/3d-jepa-decoder` checkout to avoid reusing the old pilot source. This uses the
user's own trusted PyTorch checkpoint files; do not load untrusted checkpoints.

The local CPU suite verifies tiny4³/24-wide backbones, two training updates,
8³ extraction and three small held-out fixtures. Those reports carry
`verification_only=true`; they are not scientific reconstruction results.
Legacy JEPA root Python files remain unchanged for checkpoint compatibility.

To rebuild the notebook: `python -m tools.build_decoder_notebook`.
