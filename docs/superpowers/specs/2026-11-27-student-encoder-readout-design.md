# Frozen final student encoder: full-to-partial geometry readout

The user explicitly chose: train a new decoder on full clouds encoded by the
final student encoder, then evaluate that same decoder with full clouds and
single-camera partial clouds. Freeze the encoder. Neither EMA teacher features
nor the JEPA predictor enter either reconstruction. Show reconstructed front
and back views and make the overlay legible.

## Approach

Use the final `runs/mixed/last.pt` student weights. Reuse the existing geometry-ID
split, local occupancy MLP3x128, supervision queries,3000 updates, metrics and GPU
hardware detection. Train on normalized full-cloud student cell features only.
Evaluate student_full, student_partial, training-only per-cell mean, wrong-object
partial and same-family wrong-object partial controls. Fixed4 views for45 test
objects, optional24. Query a fixed64³ lattice in chunks. No fine-tuning of JEPA.

For both inputs, call the student encoder directly with every grid position
included. A cell with no input samples has zero point content plus its fixed
positional embedding; the Transformer contextualizes it. Partial inputs contain
observed XYZ only. This dense-grid diagnostic differs from JEPA's observed-token
camera context path. It tests full-to-partial transfer without the predictor;
its partial failure would not prove absence of useful information. Normalization
matches the preceding readout. No global pooled feature or hidden geometry enters
any decoder query; each query reads its containing cell feature plus position.

Alternatives: retain EMA teacher readout (does not answer the user's student
question); train another decoder directly on partial features (changes the
requested full-to-partial test). The selected approach follows the clarification.

## Output and isolation

New subpackage `object_grid_jepa/student_readout/` reuses immutable decoder
primitives. Keep all existing JEPA and decoding Python files byte-identical so
previous source-bound checkpoints remain compatible. New student caches and
checkpoint provenance have their own source/content hashes and feature names.
Use a separate GitHub-backed Colab notebook and checkout/output folders. Restore
the existing dataset/results archives; cache data locally, save outputs to Drive.
Local work stays tiny and CPU-friendly; actual extraction/training/eval in Colab.

For each predeclared example, create separate full-input and partial-input2x3
figures: input cloud/front reconstruction/front overlay, ground-truth back/back
reconstruction/back overlay. Overlay uses blue ground-truth feature edges and
sparse translucent orange reconstructed surface samples, not layered solid
triangles. Same physical axes/camera angles, a legend, and shared display bounds
across both input conditions. Save meshes and report full/hidden metrics with
failure penalties. Reuse completed cases only when their protocol and promised
PNG/PLY deliverables remain intact. Keep per-metric valid-case counts visible.

Authorization: implement the clarified pipeline and clearer visualization under
the ongoing GitHub/Colab delivery workflow. Routine implementation choices stay
with the implementer; no further design approval question is needed.
