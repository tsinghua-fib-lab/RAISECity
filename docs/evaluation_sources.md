# Evaluation implementation sources

The evaluation integration refactors the user-supplied UrbanWorld evaluation
archive and its supplementary experiment scripts. The archive did not contain a
single upstream repository identifier for the full pipeline. Do not attribute the
whole integration to VBench or claim a verified common origin for every script.
No experiment data or numerical result files are distributed here.

| Component | Source | Integration |
| --- | --- | --- |
| LPIPS | https://github.com/richzhang/PerceptualSimilarity | Call the installed package; AlexNet, normalized RGB |
| FID/KID | https://github.com/Lightning-AI/torchmetrics | Call installed image metrics, backed by torch-fidelity |
| CLIP | https://github.com/openai/CLIP | Official package, external pretrained weights |
| DINOv2 | https://github.com/facebookresearch/dinov2 | External model; adjacent-frame cosine from the local archive |
| LAION aesthetics | https://github.com/LAION-AI/aesthetic-predictor | External linear-head weights with CLIP ViT-L/14 |
| Video metric family | https://github.com/Vchitect/VBench | Conceptual correspondence; local formulas differ from official VBench |
| Uni3D | https://github.com/baaivision/Uni3D | External giant model API; independently written geometry sampling/adapter |
| Uni3D image scoring reference | https://github.com/Tencent-Hunyuan/HY3D-Bench | Consulted to understand cross-modal scoring; no source is vendored |

VBench's subject score includes a first-frame comparison and nonnegative clipping;
this implementation preserves the archived DINOv2 adjacent-frame formula instead.
The archive's hand-crafted imaging quality score is not MUSIQ and is not exposed
as MUSIQ. Its ResNet similarity utility is not Uni3D and is not substituted for it.

Uni3D model and image encoders align normalized 3D and image features. The adapter
uses an explicit area-weighted surface sample, bounding-box normalization and
constant RGB. It does not copy HY3D-Bench's sampling pipeline or bundled code.
The archived experiment-specific Uni3D code was not available, so historical
score equivalence has not been verified.

VLM pointwise and pairwise prompts retain the supplied archive's scoring rubrics;
the generic building rubric is separately documented. Arena sampling is now
balanced by unordered method matchup, and bidirectional VLM comparisons require
both responses to be valid. These rules intentionally differ from older pooled
sampling/call-count summaries; saved parameters identify the chosen implementation.

Dependencies and external model repositories retain their own licenses and notices.
For example, LAION aesthetic-predictor and BAAI Uni3D use MIT, and VBench uses
Apache-2.0. Consult the chosen model's license when obtaining its weights. This
integration does not redistribute those model weights or third-party source trees.
