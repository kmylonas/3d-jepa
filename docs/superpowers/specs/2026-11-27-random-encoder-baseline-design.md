# Matched trained-versus-random frozen encoder readout

User approved the comparison: train the same decoder procedure on an untrained
frozen encoder to determine what geometry JEPA training adds. Evaluate both full
and camera-partial inputs, retaining the previously clarified dense-grid setup.

## Matched experiment

Two frozen encoders with identical architecture and fixed positional embeddings:
JEPA final student from mixed/last.pt versus a fresh Encoder initialized with the
original JEPA run seed. Direct Encoder construction matches the first student
construction in GridJEPA; no trained parameters are copied into the random arm.
No teacher or predictor features. Use the existing normalization and every grid
position for both inputs. No-sample cells start with zero content plus position.

Train a separate local occupancy MLP on each feature space. Both heads start
from identical weights, have3x128 hidden layers, seed17,3000 updates,4x1024 queries,
AdamW, the same object/query sequence and fixed full-cloud validation every100.
Each chooses its own lowest validation-BCE checkpoint. Cache supervision queries
and occupancy labels once per object so the two arms use exactly identical data.
Feature caches carry encoder fingerprints, source/config/runtime signatures and
per-record checksums. Resume refuses incompatible identities. Encoders never train.

Run both arms together in a new Colab experiment, rather than comparing an old
head from another GPU/runtime with a newly fitted random head. No original JEPA
retraining, no dataset regeneration, no edits to previous source-bound Python.
The frozen random encoder's weights/fingerprint and initialization seed are saved
for reproducibility. This is a one-initialization pilot, not a multi-seed result.

## Assessment and output

Same45 held-out objects,4 predeclared camera views (optional24),64³ query lattice
and shared surface samples. Report each arm's full/partial volume IoU, full and
hidden-surface distance/F-score, explicit failed-reconstruction penalties. Report
paired per-object bootstrap gains (positive favors JEPA) using matched cases;
show valid-pair counts when metrics are undefined. Intervals are conditional on
this encoder/head seed, not variation across training runs. Interpret full and
hidden geometry separately; occupancy targets are geometry supervision for the
readout, not evidence that the whole pipeline is self-supervised.

Predetermine two test IDs per family. For each input mode show GT, JEPA and random
reconstructions from front/back. Both decoders are fitted; only the random encoder
is untrained. Save PLYs, PNGs, metrics, paired gains and train curves. Completed
cases resume only when source/protocol and artifact digests agree.

Dataset/features stay temporary in Colab. Weights/results/logs go to a separate
Drive folder. Detect actual CUDA and precision; local tests use only tiny CPU
fixtures. Prior JEPA, decoding and student_readout Python are immutable to retain
all previous checkpoint source fingerprints.

Approaches: reusing the trained decoder on random features would test feature
alignment, not random-feature quality. Reusing older reports could mix runtime
and fitting differences. The chosen matched two-head experiment directly follows
the user's approved comparison. Routine implementation follows the existing
inline GitHub/Colab workflow; no further approval question is needed.
