"""Lazy Click commands for scene and building evaluation."""

from functools import wraps
from pathlib import Path

import click

from .data import fingerprint, load_manifest, read_json, save_results


def inputs(function):
    function = click.option("--output", required=True, type=click.Path(file_okay=False, path_type=Path))(function)
    return click.option("--manifest", required=True, type=click.Path(exists=True, dir_okay=False, path_type=Path))(
        function
    )


def gpu(function):
    function = click.option("--batch-size", default=8, type=click.IntRange(min=1), show_default=True)(function)
    return click.option(
        "--device", default="cuda", show_default=True, help="cuda chooses a lightly loaded visible GPU; cpu is opt-in."
    )(function)


def guarded(function):
    @wraps(function)
    def wrapped(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        except ImportError as exc:
            raise click.ClickException(
                f"Missing optional evaluation dependency: {exc}. See docs/evaluation.md."
            ) from exc
        except (ValueError, OSError, RuntimeError, KeyError) as exc:
            raise click.ClickException(str(exc)) from exc

    return wrapped


def names(value):
    result = [s.strip() for s in value.split(",") if s.strip()]
    if len(set(result)) != len(result):
        raise ValueError("Duplicate metric names")
    return result


def finish(output, task, records, manifest, parameters, extra=None):
    parameters = {**parameters, "manifest_sha256": fingerprint(manifest)}
    metadata = save_results(output, task, records, parameters, extra)
    click.echo(f"Saved {len(records)} records to {output}; failed samples: {metadata['failed']}")
    if metadata["failed"] or any(row.get("error") for row in extra or []):
        raise click.ClickException("Some evaluations failed; inspect details.json (valid results were saved).")


@click.group("eval")
def evaluation():
    """Evaluate scenes, buildings, VLM judgments and human annotations."""


@evaluation.group()
def scene():
    """Region layout and street-level appearance/consistency."""


@scene.command("layout")
@inputs
@gpu
@click.option("--metrics", default="lpips,edge_iou", show_default=True)
@click.option("--size", default=841, type=click.IntRange(min=7))
@click.option("--edge-threshold", default=50, type=click.IntRange(1, 127))
@guarded
def scene_layout(manifest, output, device, batch_size, metrics, size, edge_threshold):
    from .scene import layout

    records = layout(load_manifest(manifest), names(metrics), device, size, edge_threshold)
    finish(
        output,
        "scene.layout",
        records,
        manifest,
        {
            "metrics": names(metrics),
            "device": device,
            "size": size,
            "edge_threshold": edge_threshold,
            "lpips_size": 224,
            "lpips_net": "alex",
        },
    )


@scene.command("aesthetic")
@inputs
@gpu
@click.option("--weights", required=True, type=click.Path(exists=True, dir_okay=False))
@guarded
def scene_aesthetic(manifest, output, device, batch_size, weights):
    from .scene import aesthetic

    records = aesthetic(load_manifest(manifest), weights, device, batch_size)
    finish(
        output,
        "scene.aesthetic",
        records,
        manifest,
        {
            "device": device,
            "model": "ViT-L/14",
            "weights_sha256": fingerprint(weights),
            "aggregation": "mean over images",
            "head": "Linear(768,1)",
        },
    )


@scene.command("consistency")
@inputs
@gpu
@click.option("--stride", default=1, type=click.IntRange(min=1))
@click.option("--max-frames", default=0, type=click.IntRange(min=0), help="0 reads all frames.")
@click.option("--dino-repo", type=click.Path(exists=True, file_okay=False))
@click.option("--dino-weights", type=click.Path(exists=True, dir_okay=False))
@guarded
def scene_consistency(manifest, output, device, batch_size, stride, max_frames, dino_repo, dino_weights):
    from .scene import consistency

    records = consistency(load_manifest(manifest), device, batch_size, stride, max_frames, dino_repo, dino_weights)
    finish(
        output,
        "scene.consistency",
        records,
        manifest,
        {
            "device": device,
            "model": "dinov2_vits14",
            "stride": stride,
            "max_frames": max_frames,
            "aggregation": "mean adjacent cosine per video; equal video weight",
            "weights_sha256": fingerprint(dino_weights) if dino_weights else None,
        },
    )


@evaluation.group()
def building():
    """Single-building images, shape coherence and rendered texture quality."""


def quality_command(field, default_metrics):
    @inputs
    @gpu
    @click.option("--metrics", default=default_metrics, show_default=True)
    @click.option("--size", default=1024, type=click.IntRange(min=7))
    @click.option("--kid-subset", default=50, type=click.IntRange(min=2))
    @click.option("--seed", default=42, type=int)
    @guarded
    def command(manifest, output, device, batch_size, metrics, size, kid_subset, seed):
        from .building import quality

        records, extra = quality(
            load_manifest(manifest), names(metrics), device, batch_size, kid_subset, seed, field, size
        )
        finish(
            output,
            f"building.{field}",
            records,
            manifest,
            {
                "metrics": names(metrics),
                "field": field,
                "device": device,
                "size": size,
                "kid_subset": kid_subset,
                "seed": seed,
                "batch_size": batch_size,
                "distribution_size": 299,
                "inception_features": 2048,
                "clip_model": "ViT-B/32",
            },
            extra,
        )

    return command


building.command("image", help="Compare image to reference; FID/KID are computed per method.")(
    quality_command("image", "fid,kid,ssim,clip_image")
)
building.command("texture", help="Compare render to reference; never assumes a rendered GT.")(
    quality_command("render", "fid")
)


@building.command("shape")
@inputs
@click.option("--device", default="cuda")
@click.option("--uni3d-repo", required=True, type=click.Path(exists=True, file_okay=False))
@click.option("--weights", required=True, type=click.Path(exists=True, dir_okay=False))
@click.option("--clip-weights", required=True, type=click.Path(exists=True, dir_okay=False))
@click.option("--points", default=8192, type=click.IntRange(min=512))
@click.option("--seed", default=42, type=int)
@guarded
def building_shape(manifest, output, device, uni3d_repo, weights, clip_weights, points, seed):
    from .building import shape

    records = shape(load_manifest(manifest), uni3d_repo, weights, clip_weights, device, points, seed)
    finish(
        output,
        "building.shape",
        records,
        manifest,
        {
            "device": device,
            "points": points,
            "seed": seed,
            "encoder": "Uni3D giant",
            "image_encoder": "EVA02-E-14-plus",
            "sampling": "area-weighted surface",
            "normalization": "bbox center; longest extent 1.96",
            "rgb": "constant 100/255",
            "weights_sha256": fingerprint(weights),
            "clip_weights_sha256": fingerprint(clip_weights),
        },
    )


@evaluation.group()
def judge():
    """VLM pointwise, pairwise and three-dimension building evaluation."""


def judge_command(mode):
    @inputs
    @click.option("--model", required=True)
    @click.option("--workers", default=4, type=click.IntRange(min=1))
    @click.option("--prompt-file", type=click.Path(exists=True, dir_okay=False))
    @click.option("--strategy", type=click.Choice(["candidate", "arena"]), default="arena")
    @click.option("--candidate")
    @click.option("--count", default=20, type=click.IntRange(min=1), help="Pairs per method matchup.")
    @click.option("--seed", default=42, type=int)
    @guarded
    def command(manifest, output, model, workers, prompt_file, strategy, candidate, count, seed):
        from urbanworld.common.vlm import VLMClient
        from .judge import run
        from .human import build_pairs, pairwise_summary

        data = read_json(manifest)
        explicit_pairs = isinstance(data, dict) and "pairs" in data
        rows = load_manifest(manifest, "pairs" if mode == "pairwise" and explicit_pairs else "samples")
        if mode == "pairwise" and not explicit_pairs:
            rows = build_pairs(rows, strategy, candidate, count, seed)
        client = VLMClient(model=model)
        if not client.api_key:
            raise ValueError("Configure VLM_API_KEY (or OPENROUTER_API_KEY) before API evaluation")
        records, params = run(rows, client, mode, output, workers, prompt_file)
        params.update(strategy=strategy, candidate=candidate, count=count, seed=seed, explicit_pairs=explicit_pairs)
        finish(
            output,
            f"judge.{mode}",
            records,
            manifest,
            params,
            pairwise_summary(records) if mode == "pairwise" else None,
        )

    return command


for _mode in ("pointwise", "pairwise", "building"):
    judge.command(_mode)(judge_command(_mode))


@evaluation.group()
def human():
    """Prepare blinded annotation material and aggregate completed CSVs."""


@human.command("prepare")
@inputs
@click.option("--mode", type=click.Choice(["pointwise", "pairwise"]), default="pairwise")
@click.option("--strategy", type=click.Choice(["candidate", "arena"]), default="arena")
@click.option("--candidate")
@click.option("--count", default=20, type=click.IntRange(min=1))
@click.option("--seed", default=42, type=int)
@guarded
def human_prepare(manifest, output, mode, strategy, candidate, count, seed):
    from .human import prepare

    rows = prepare(load_manifest(manifest), output, mode, strategy, candidate, count, seed)
    click.echo(f"Prepared {len(rows)} items. Keep manifest.json private; share assets and annotation_template.csv.")


@human.command("analyze")
@inputs
@click.option("--annotations", required=True, type=click.Path(exists=True))
@guarded
def human_analyze(manifest, output, annotations):
    from .human import analyze

    mode = "pairwise" if "pairs" in read_json(manifest) else "pointwise"
    rows = load_manifest(manifest, "pairs" if mode == "pairwise" else "samples")
    records, extra = analyze(rows, annotations, mode)
    finish(
        output,
        f"human.{mode}",
        records,
        manifest,
        {
            "mode": mode,
            "aggregation": "pooled valid annotations",
            "win_rate": "wins / (wins + losses + ties); invalid excluded",
            "preference_rate": "(wins + 0.5*ties) / valid",
        },
        extra,
    )


@evaluation.command("analyze")
@inputs
@click.option("--mode", type=click.Choice(["compare", "agreement"]), default="compare")
@click.option("--baseline")
@click.option("--dimensions", help="Comma-separated higher-is-better score keys for comparison.")
@click.option("--threshold", default=4.0, type=click.FloatRange(min=0))
@click.option("--metric", default="vlm_score", help="Score key for human/VLM agreement.")
@guarded
def analysis_command(manifest, output, mode, baseline, dimensions, threshold, metric):
    from .analysis import agreement, compare

    records, extra, params = (
        agreement(manifest, metric)
        if mode == "agreement"
        else compare(manifest, names(dimensions) if dimensions else None, baseline, threshold)
    )
    finish(output, f"analysis.{mode}", records, manifest, params, extra)
