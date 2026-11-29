# 3D JEPA pilot

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kmylonas/3d-jepa/blob/main/notebooks/object_grid_jepa_colab.ipynb)

A small fixed-grid JEPA experiment for predicting complete-object latent features
from partial point clouds. Procedural boxes, cans and bottles supply complete
surface clouds and simulated depth-camera views. Compare block-only training
with a mixture of block masks and camera partials using an EMA teacher.

Open the notebook above, select a **GPU runtime**, and run its cells in order.
The notebook fetches this repository, installs dependencies, generates the
dataset, checks the detected hardware, runs a smoke test, then trains and
evaluates both conditions. **No source ZIP or dataset upload is required.**

Google Drive saving is enabled by default for model checkpoints, logs, figures
and reports. **The dataset stays in temporary Colab storage and is not saved to
Drive.** After runtime loss, regenerate the dataset before resuming. The final
cell saves a results ZIP to Drive and downloads it to return for analysis.
The actual source commit and small dataset manifest/audit are recorded with the results.

Commands stream live output and save logs to `object_grid_jepa_pilot/logs` on
Drive. Quiet commands emit a 15-second heartbeat. Dataset generation reports
completed/reused views, elapsed time and a render ETA; its raycasting runs on
CPU, while model training uses the detected GPU.

See [the detailed instructions](object_grid_jepa/README.md) for configuration,
local checks, evaluation controls and interpretation. Generated data, model
checkpoints, environments, archives and notebook outputs are excluded from Git.

Local verification uses CPU-friendly checks. The local decoder has CPU-sized integration checks; its full GPU training and
reconstruction assessment are run from the separate notebook below.

## Decode local features into surfaces

[Open the decoder Colab notebook](https://colab.research.google.com/github/kmylonas/3d-jepa/blob/main/notebooks/object_grid_jepa_decoder_colab.ipynb).
It restores your existing dataset and mixed-model results ZIPs from Drive,
freezes the JEPA, and trains a local occupancy decoder. It displays full truth,
camera input, teacher reference and predicted surfaces, including a back view
and error heatmap. No dataset regeneration or original JEPA training is needed.

See [decoder details and interpretation](object_grid_jepa/decoding/README.md).
Caches stay local; decoder weights, logs, geometry and reports save to Drive.

## Inspect the final student encoder without the predictor

[Open the student readout Colab](https://colab.research.google.com/github/kmylonas/3d-jepa/blob/main/notebooks/object_grid_jepa_student_readout_colab.ipynb).
Train a new decoder on frozen final-student full-cloud features, then evaluate
that same decoder on both full clouds and camera partials. No teacher features
or JEPA predictor enter this experiment. Front/back reconstructions and blue
wireframe/orange sampled overlays make the geometry easier to compare.
See [experiment details](object_grid_jepa/student_readout/README.md), including
the dense-grid handling of cells without observations. Existing results are preserved.

## Compare JEPA with an untrained frozen encoder

[Open the matched encoder comparison Colab](https://colab.research.google.com/github/kmylonas/3d-jepa/blob/main/notebooks/object_grid_jepa_encoder_comparison_colab.ipynb).
It fits separate geometry decoders on trained/random frozen encoder features
with identical initialization, queries, labels, sampling schedule and budget,
then measures paired full/partial reconstruction gains on held-out objects.
See [comparison details](object_grid_jepa/encoder_comparison/README.md).

## Compare encoder and predictor pathways

[Open the three-pathway comparison Colab](https://colab.research.google.com/github/kmylonas/3d-jepa/blob/main/notebooks/object_grid_jepa_predictor_comparison_colab.ipynb).
It fits three matched local geometry decoders: trained encoder, random encoder,
and trained encoder plus trained JEPA predictor. Models remain frozen; all heads
train on full clouds and evaluate both full and camera-partial clouds. The report
includes paired hidden-surface scores and matched front/back reconstructions.
This compares original inference pathways; the predictor uses observed-cell
context while encoder-only baselines use all grid cells.
Existing dataset/pilot ZIPs are reused, with isolated Drive outputs.
See [pathway details](object_grid_jepa/predictor_comparison/README.md).
