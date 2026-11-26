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

Local verification uses CPU-friendly checks. Full GPU training and evaluation
have not yet run; the pilot does not include a geometry decoder.
