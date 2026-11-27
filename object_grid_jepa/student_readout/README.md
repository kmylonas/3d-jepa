# Final student encoder geometry readout

[Open the student readout Colab](https://colab.research.google.com/github/kmylonas/3d-jepa/blob/main/notebooks/object_grid_jepa_student_readout_colab.ipynb).
Select a GPU runtime, set the two Drive archive paths and run the cells.

Train a new local occupancy decoder using full-cloud features from the frozen
final student encoder (`runs/mixed/last.pt`). Evaluate this exact decoder with:

- Full cloud → final student encoder → local decoder.
- Camera partial XYZ → final student encoder → same local decoder.

There are no EMA teacher feature or JEPA predictor calls. Decoder supervision,
geometry splits, architecture and update budget match the earlier readout.
A query reads one local cell latent and its continuous position. No global pooling.

Both modes include every fixed grid position in the student Transformer. Cells
without observed surface samples start with zero point content plus positional
embedding. The encoder produces contextual latents for these cells. This is a
**dense-grid student diagnostic**, different from the observed-token encoder
context in the JEPA camera-prediction path. Partial-cloud results measure transfer
from full-cloud decoder training and from the student's previous input pattern;
a failure alone does not establish that student features contain no geometry.

Use the same300-object dataset and geometry-ID train/validation/test split.
Training uses210 full-cloud student records; checkpoint selection uses45 full-cloud
validation objects. Test45 objects with four fixed camera views, optionally24.
Report full/hidden volume IoU, mean surface distance,2mm F-score and hidden true
surface completeness. Uncertainty clusters by object. Empty/degenerate/full-field
outputs are penalized, not omitted. Undefined metrics have explicit valid-case
counts in both JSON and Markdown. Controls: training-only per-cell mean student
features, wrong partial context, and wrong same-family partial context.

The first two test IDs per family are selected before assessment. Each gets two
six-panel figures: full-input and partial-input. Show the input, front/back solid
reconstruction, ground-truth back and front/back overlays. Overlays use blue true
feature edges and sparse orange surface samples with alpha0.28; solid triangle
layers no longer obscure the comparison. Shared physical bounds are used for
both input modes, and a legend labels the colors. Camera back views rotate the
same surface and do not contribute input. Reuse checks verify per-case SHA256 digests of promised meshes and selected
figures, so missing/corrupt deliverables cause that case to regenerate.

Existing JEPA and prior decoding Python remain byte-identical. New source and
cache hashes are separate; the earlier teacher decoder checkpoints stay valid.
Only the new decoder is trained. Restore the original dataset/results ZIPs;
no regeneration or original JEPA training. Data/features stay in Colab temporary
storage. Save decoder weights, reports, figures, meshes, provenance and live logs
to `MyDrive/object_grid_jepa_student_readout`. Archive checksums and exact feature
record hashes bind resume. Different source/GPU/precision or feature bytes can
require a new output directory; old Drive provenance is never overwritten.

The code uses the user's own trusted checkpoints. It detects actual GPU support
and uses native BF16/FP16 for frozen extraction, float32 for the local decoder,
and bounded query chunks. CPU-sized integration checks use a tiny4³ backbone,
two decoder updates and8³ assessment and are marked verification-only. Run the
full experiment in Colab to establish reconstruction quality.

Rebuild notebook with `python -m tools.build_student_readout_notebook`.

The pilot loader requires the final checkpoint step to equal its declared update
budget; an interrupted last.pt is rejected. Full and partial extraction signatures
must match. Resuming with the same resolved commit accepts main/SHA aliases
without rewriting original source provenance. Use the original pilot results ZIP
with both mixed/best.pt and mixed/last.pt; the current restore adapter requires
both archive members although only last.pt supplies student features.
