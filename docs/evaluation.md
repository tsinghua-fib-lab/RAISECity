# Evaluation

UrbanWorld provides independent evaluation commands for scenes and buildings.
Inputs are external JSON manifests. No images, meshes, model weights, annotations,
historical results or private data paths are included in the package.

## Install

Keep the existing uv environment and CUDA stack:

```bash
uv sync --extra eval-image   # SSIM/PSNR, LPIPS, FID/KID, CLIP image similarity
uv sync --extra eval-video   # DINOv2 video consistency and LAION aesthetics
# Combine extras in one sync command if both are needed.
uv sync --extra eval-image --extra eval-video
uv run urbanworld eval --help
```

Commands below assume the existing project environment is active. Otherwise prefix
them with `uv run --no-sync` after installing the selected extras.

The torchvision version matches this repository's locked torch 2.5.1/CUDA 12.1.
Evaluation extras are opt-in and are not added to the generation `all` extra.
The refreshed lock also resolves the repository's previously unrecorded `env-*`
extras. Their existing constraints select geopandas 0.14.4, lxml 5.4.0 and protobuf
5.29.6, replacing older lock selections; their dependency declarations are unchanged.
Neural libraries are loaded only by commands that need them. VLM and human
evaluation use core dependencies; correlations additionally need scipy.
CLIP is installed from its official repository, not the unrelated PyPI `clip` package.

Neural metrics default to CUDA. `--device cuda` selects a lightly loaded GPU when
possible and respects `CUDA_VISIBLE_DEVICES`. Use `--device cuda:N` to choose one,
or explicitly `--device cpu` for supported metrics. Uni3D requires CUDA.
There is no automatic CPU fallback. Non-neural SSIM, PSNR and Edge-IoU run on CPU.

LPIPS, CLIP and Inception metrics may download pretrained weights to their library
caches on first use. DINOv2 defaults to torch.hub; for local loading pass both
`--dino-repo` and `--dino-weights`. LAP and Uni3D require explicit weight paths.
If downloads fail, check connectivity and HTTP_PROXY, HTTPS_PROXY, ALL_PROXY and
NO_PROXY. Do not change CUDA packages to work around a network failure.

## Input manifests

Use a JSON array or `{"samples": [...]}`. Each record requires `id` and `method`.
The pair `(method, id)` must be unique. Paths are relative to the manifest directory
or absolute. Unknown optional fields such as `scene_id`, `building_id`, `view_id`
and `category` are allowed. They are labels, not implicit matching instructions.

```json
{
  "samples": [
    {
      "id": "building_001_view_01",
      "method": "method_a",
      "image": "images/generated.png",
      "reference": "references/expert.png",
      "render": "renders/building.png",
      "mesh": "meshes/building.glb"
    }
  ]
}
```

Only the fields needed by the selected command are required:

| Command | Input fields | Default metrics |
| --- | --- | --- |
| `scene layout` | `image`, `reference` | LPIPS, Edge-IoU |
| `scene aesthetic` | `image` | LAION aesthetic score |
| `scene consistency` | `video` | DINOv2 adjacent-frame similarity |
| `building image` | `image`, `reference` | FID, KID, SSIM, CLIP image similarity |
| `building texture` | `render`, `reference` | FID |
| `building shape` | `mesh`, `reference` | Uni3D-I |
| `judge pointwise` | `image` | Integer VLM score, 0–10 |
| `judge building` | `image`, `reference`, `references` | Three building scores, 0–5 |

For `judge building` only, `reference` is the rendered **3D prior**, and `references`
is a nonempty list of street-view image paths. Use a separate manifest when these
roles differ from the reference used in image or texture metrics.

Each layout record must already describe an aligned region or crop. Crop and
align the map and rendering before evaluation; resizing does not establish
geographic correspondence. For building comparisons, supply an explicit
generated/reference pair per building/view. Use the same evaluated IDs across
methods for comparable scores; the evaluator does not silently intersect image
datasets or infer a reference from a filename.

## Scene evaluation

```bash
urbanworld eval scene layout --manifest layout.json --output results/layout/
urbanworld eval scene aesthetic --manifest views.json \
  --weights /path/to/sa_0_4_vit_l_14_linear.pth --output results/aesthetic/
urbanworld eval scene consistency --manifest videos.json \
  --batch-size 8 --stride 1 --max-frames 0 --output results/consistency/
```

- Layout: RGB images are resized with PIL bicubic to 841×841 for Edge-IoU;
  Canny uses thresholds 50/100 on grayscale. Empty edge unions score 0. Set
  `--size` or `--edge-threshold` explicitly to change this. LPIPS always uses
  AlexNet, torchvision Resize(224,224), and RGB normalization to [-1,1].
- Aesthetics: OpenAI CLIP ViT-L/14, L2-normalized image features, and the
  LAION Linear(768,1) head. Report the mean across images.
- Consistency: DINOv2 ViT-S/14, Resize(256), CenterCrop(224), ImageNet normalization,
  adjacent-frame cosine similarity, with no clamp and no first-frame term.
  Decode frames in order; `stride` subsamples and `max-frames` caps the selected
  prefix (0 means all). Report the mean within each video, then equal video weight
  per method. Videos need at least two selected frames. This is the archived local
  metric, not the official VBench implementation. No scene/foreground masks are used.

## Building evaluation

```bash
urbanworld eval building image --manifest buildings.json --output results/image/
urbanworld eval building image --manifest buildings.json \
  --metrics psnr,ssim,lpips,clip_image --output results/paired/
urbanworld eval building texture --manifest buildings.json --output results/texture/
```

SSIM uses grayscale uint8 images resized to 1024×1024 (PIL bicubic).
PSNR uses RGB at the same resolution. `--size` changes these paired metrics only.
CLIP similarity is image–image cosine with ViT-B/32 and its standard preprocessing.
FID/KID use TorchMetrics, RGB resized to 299×299 via torchvision, uint8 input,
Inception features of dimension 2048, and batches controlled by `--batch-size`.
They compare whole collections **per method**, not averages of per-image scores.
Each valid row contributes one generated and one reference image; repeated
references receive repeated weight. Deduplicate or balance the manifest as needed.
Use `--kid-subset` to explicitly choose a subset size (default 50); there is no
silent reduction for small datasets. KID also records its subset standard deviation.
Negative finite KID estimates are preserved. Random sampling uses `--seed` (42).
Texture references are real/expert images supplied by you, not automatically
substituted with another generated model's renderings.

### Uni3D shape coherence

This adapter calls the public BAAI Uni3D model. Supply an external checkout,
the **giant** model checkpoint and the matching EVA02-E-14-plus image checkpoint.
Install the upstream Uni3D runtime requirements, including its compiled
`pointnet2_ops` extension, in a compatible GPU environment. The `eval-shape` extra
provides Python-side libraries; it does not install that CUDA extension or vendor
the upstream source. An existing dedicated Uni3D environment can run the command
with this project's `src/` on PYTHONPATH.

```bash
urbanworld eval building shape --manifest buildings.json \
  --uni3d-repo /path/to/Uni3D --weights /path/to/uni3d-giant.pt \
  --clip-weights /path/to/eva-clip.bin --points 8192 --seed 42 \
  --output results/shape/
```

Mesh surfaces are sampled proportional to triangle area with a seeded RNG.
Point clouds use seeded vertex sampling. Geometry is centered on its bounding box
and its longest extent scaled to 1.96. RGB is a constant 100/255. The score is the
cosine similarity of Uni3D point features and the reference image features.
The checkpoint dimensions must match; incompatible weights fail explicitly.
The original experiment's Uni3D implementation was absent from the supplied
archive. This documented sampling recipe is **not verified to reproduce those
historical shape scores**. It is neither Chamfer distance nor a mesh accuracy test.

## VLM evaluation

Use the existing VLM_API_KEY/OPENROUTER_API_KEY and VLM_BASE_URL configuration.
Do not place credentials in manifests. Commands send the selected images to the
configured endpoint and incur the provider's charges. Choose the model explicitly.

```bash
urbanworld eval judge pointwise --manifest views.json --model MODEL --output results/judge/
urbanworld eval judge building --manifest building_judge.json --model MODEL --output results/building_judge/
urbanworld eval judge pairwise --manifest views.json --strategy candidate \
  --candidate method_a --count 20 --seed 42 --model MODEL --output results/pairwise/
```

Pointwise and pairwise default prompts preserve the supplied archive's prompts.
The three-dimension building rubric is a compact generic rubric. Use
`--prompt-file` for a different rubric, keeping the required response format.
Model, prompt, prompt hash, raw responses and parsing failures are saved.
Temperature is 0. Original image bytes are sent; no JPEG re-encoding is performed.
Results are checkpointed as rows complete. Rerunning overwrites the chosen result
directory and makes fresh calls; there is no implicit resume or cached-score reuse.

Candidate compares one method with each other method. Arena samples **equal counts
for each unordered method matchup**, rather than sampling opponents from one pooled
image collection. `--count` is pairs per matchup, sampled without replacement from
the image Cartesian product. It is not a geographical/view alignment rule. Use
an explicit pairs manifest when fixed scene/view correspondence matters:

```json
{"pairs": [{"id": "p001", "left": {"method": "a", "image": "a.png"},
                         "right": {"method": "b", "image": "b.png"}}]}
```

Both image orders are evaluated. Consistent judgments yield a winner; contradictory
judgments yield a tie. Both calls must be valid. Failed/malformed responses are
invalid, never ties or numeric zeros. Summaries contain wins, losses, ties, invalid
counts, strict `wins/valid` and `(wins+0.5*ties)/valid` preference rate, per opponent
and pooled (`opponent=__all__`). All rates are fractions in [0,1].

## Human evaluation

```bash
urbanworld eval human prepare --manifest views.json --mode pairwise \
  --strategy arena --count 20 --seed 42 --output human_eval/
# For 0–10 single-image ratings use --mode pointwise; count means images per method.
urbanworld eval human analyze --manifest human_eval/manifest.json \
  --annotations annotations/ --output results/human/
# To evaluate precisely the human pairs with a VLM:
urbanworld eval judge pairwise --manifest human_eval/manifest.json \
  --model MODEL --output results/vlm_same_pairs/
```

Preparation requires an empty destination and produces anonymous asset filenames,
a blank CSV and a private manifest. Share only assets, the CSV template and
INSTRUCTIONS.txt; the manifest reveals method identities. Annotators enter an
identifier and A/B/TIE or a 0–10 score. Unanswered rows remain blank. Analysis reads
CSV files recursively and rejects unknown IDs, invalid values and duplicate
annotator/ID entries. If annotator is blank, the CSV's relative path is its identity.
Pointwise scores and pairwise counts pool valid annotations; incomplete annotators
therefore receive weight proportional to their answered items. Use the same
completed sample set if equal annotator weighting is required.

## Compare experiments, reflection outcomes or annotators

```json
{
  "baseline": "full",
  "dimensions": ["structure_sanity", "texture_alignment", "structure_alignment"],
  "experiments": [
    {"name": "full", "results": "full/details.json", "method": "method_a"},
    {"name": "variant", "results": "variant/details.json", "method": "method_a"}
  ]
}
```

```bash
urbanworld eval analyze --manifest experiments.json --mode compare \
  --threshold 4 --output results/comparison/
urbanworld eval analyze --manifest agreement.json --mode agreement \
  --metric vlm_score --output results/agreement/
```

Comparison uses the common valid IDs across all experiments and reports per-score
mean deltas, lower/equal/higher counts, and the fraction where **all** selected
dimensions meet the threshold. Select higher-is-better quality scores for this
pass-rate analysis, not distances such as FID. First/final reflection results can
be compared in the same way. This command analyzes existing outputs; it does not
regenerate images or meshes.

Agreement uses aligned IDs and method identities, per-image human means, Pearson
and Spearman correlations. Pairwise agreement also uses majority votes (tied votes
become TIE), percentage agreement and Cohen kappa. Constants or too few samples
produce null correlations, not misleading zeros. An optional `annotator` filter
in each experiment entry selects a particular rater for inter-annotator comparisons.
For agreement with human pointwise scores, use the manifest generated by human
preparation for both evaluators so anonymous IDs actually match.

## Outputs and limitations

`details.json` stores sample records, errors, summaries, manifest hash, parameters
and installed library versions. `summary.csv` provides method/metric/value/count
rows. Standard deviations of per-sample scores use sample standard deviation;
KID's std instead describes its sampled subsets. Infinite PSNR is represented as
the JSON string `"inf"`. Missing values are null/blank, not zeros.
Input failures are recorded, valid results are retained, and the CLI exits nonzero
if any sample or distribution metric failed. Dependency/model initialization
errors stop execution rather than silently replacing a metric. Shared references,
rendering alignment, scene selection and camera/lighting consistency remain the
caller's responsibility. Inspect counts before comparing runs.

See [evaluation_sources.md](evaluation_sources.md) for provenance and implementation differences.

Validation of this integration: the automated tests cover manifests, anonymization,
annotation errors, score aggregation, paired experiment alignment, CPU image
metrics, geometry sampling and video batching with a small test encoder. Archived
PSNR/SSIM/Edge-IoU functions were also compared on external images. Real VLM API
calls, pretrained neural metric inference and CUDA/Uni3D execution have not been
validated in this sandbox; import/configuration checks do not substitute for those runs.
