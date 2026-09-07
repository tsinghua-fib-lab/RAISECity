import csv
import json
import math
from pathlib import Path

import pytest
from click.testing import CliRunner
from PIL import Image

from urbanworld.cli import main
from urbanworld.evaluation.analysis import agreement, compare, correlations, kappa
from urbanworld.evaluation.data import load_manifest, save_results, write_json
from urbanworld.evaluation.human import analyze, build_pairs, pairwise_summary, prepare
from urbanworld.evaluation.judge import consolidate, run


def samples(tmp_path, methods=("alpha", "beta", "gamma"), count=3):
    rows = []
    for m, method in enumerate(methods):
        for i in range(count):
            path = tmp_path / f"{method}-{i}.png"
            Image.new("RGB", (32, 32), (m * 70, i * 60, 0)).save(path)
            rows.append({"id": str(i), "method": method, "image": str(path), "reference": str(path)})
    return rows


def test_manifest_relative_paths_and_duplicate_validation(tmp_path):
    manifest = tmp_path / "samples.json"
    write_json(manifest, {"samples": [{"id": 1, "method": "m", "image": "a.png"}]})
    assert load_manifest(manifest)[0]["image"] == str(tmp_path / "a.png")
    write_json(manifest, [{"id": 1, "method": "m"}] * 2)
    with pytest.raises(ValueError, match="Duplicate"):
        load_manifest(manifest)
    write_json(manifest, 42)
    with pytest.raises(ValueError, match="Manifest"):
        load_manifest(manifest)


def test_pair_sampling_balances_method_matchups(tmp_path):
    rows = samples(tmp_path)
    pairs = build_pairs(rows, count=4, seed=7)
    assert pairs == build_pairs(list(reversed(rows)), count=4, seed=7)
    from collections import Counter

    matchups = Counter(tuple(sorted((p["left"]["method"], p["right"]["method"]))) for p in pairs)
    assert set(matchups.values()) == {4}
    assert len(pairs) == 12
    with pytest.raises(ValueError, match="candidate"):
        build_pairs(rows, "candidate", "missing")
    with pytest.raises(ValueError, match="unique"):
        build_pairs(rows, count=10)


def test_pairwise_direction_ties_and_failures():
    pair = {"id": "p", "left": {"method": "a"}, "right": {"method": "b"}}
    records = [dict(pair, choice=c) for c in ["LEFT", "TIE", "RIGHT", None]]
    summary = pairwise_summary(records)
    a = next(r for r in summary if r["method"] == "a" and r["opponent"] == "b")
    assert a["count"] == 3 and a["invalid"] == 1
    assert a["value"] == pytest.approx(1 / 3)
    assert a["preference_rate"] == 0.5
    assert consolidate("FIRST", "SECOND") == "LEFT"
    assert consolidate("SECOND", "FIRST") == "RIGHT"
    assert consolidate("FIRST", "FIRST") == "TIE"
    with pytest.raises(ValueError):
        consolidate("FIRST", "")


def test_human_roundtrip_and_duplicate_rejection(tmp_path):
    output = tmp_path / "blind"
    prepare(samples(tmp_path), output, "pairwise", "arena", None, 2, 42)
    pairs = load_manifest(output / "manifest.json", "pairs")
    assert all(Path(p["left"]["image"]).is_file() for p in pairs)
    template = list(csv.DictReader((output / "annotation_template.csv").open()))
    assert "method" not in template[0]
    annotations = tmp_path / "annotations.csv"
    with annotations.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["id", "annotator", "choice"])
        writer.writeheader()
        writer.writerows({"id": p["id"], "annotator": "rater1", "choice": "A"} for p in pairs)
    records, summary = analyze(pairs, annotations, "pairwise")
    assert len(records) == 6 and summary
    with annotations.open("a") as stream:
        stream.write(f"{pairs[0]['id']},rater1,A\n")
    with pytest.raises(ValueError, match="Duplicate"):
        analyze(pairs, annotations, "pairwise")
    with pytest.raises(ValueError, match="empty"):
        prepare(samples(tmp_path), output, "pairwise", "arena", None, 2, 42)


def test_pointwise_human_roundtrip(tmp_path):
    output = tmp_path / "blind"
    prepare(samples(tmp_path), output, "pointwise", "arena", None, 2, 42)
    rows = load_manifest(output / "manifest.json")
    annotations = tmp_path / "scores.csv"
    annotations.write_text("id,annotator,score\n" + "".join(f"{r['id']},human,8\n" for r in rows))
    records, _ = analyze(rows, annotations, "pointwise")
    assert len(records) == 6 and all(r["scores"]["human_score"] == 8 for r in records)


def test_vlm_invalid_results_are_not_scores(tmp_path):
    class FakeClient:
        model = "mock"

        def infer_text(self, prompt, images):
            return "11"

    records, _ = run(samples(tmp_path, ("a",), 1), FakeClient(), "pointwise", tmp_path / "out")
    assert records[0]["scores"] == {}
    assert "outside" in records[0]["error"]
    assert json.loads((tmp_path / "out/details.json").read_text())["metadata"]["failed"] == 1


def test_text_client_keeps_png_bytes_and_rejects_missing_images(tmp_path, monkeypatch):
    from urbanworld.common.vlm import VLMClient
    import base64

    client = VLMClient(api_key="test-placeholder", model="mock")
    captured = []

    def request(payload):
        captured.append(payload)
        return {"choices": [{"message": {"content": "7"}}]}

    monkeypatch.setattr(client, "_request_raw", request)
    path = samples(tmp_path, ("a",), 1)[0]["image"]
    assert client.infer_text("score", images=[path]) == "7"
    encoded = captured[0]["messages"][0]["content"][1]["image_url"]["url"]
    assert encoded.startswith("data:image/png;base64,")
    assert base64.b64decode(encoded.split(",", 1)[1]) == Path(path).read_bytes()
    with pytest.raises(ValueError, match="not found"):
        client.infer_text("score", images=[str(tmp_path / "missing.png")])
    assert len(captured) == 1


def test_compare_uses_intersection_not_unmatched_samples(tmp_path):
    full = [{"id": str(i), "method": "a", "scores": {"quality": s}} for i, s in enumerate([5, 4, 0])]
    variant = [{"id": str(i), "method": "a", "scores": {"quality": s}} for i, s in enumerate([3, 4])]
    write_json(tmp_path / "full.json", {"records": full})
    write_json(tmp_path / "variant.json", {"records": variant})
    manifest = tmp_path / "experiments.json"
    write_json(
        manifest,
        {
            "baseline": "full",
            "dimensions": ["quality"],
            "experiments": [{"name": "full", "results": "full.json"}, {"name": "variant", "results": "variant.json"}],
        },
    )
    records, summary, params = compare(manifest)
    assert len(records) == 4 and params["original_counts"]["full"] == 3
    delta = next(r for r in summary if r["method"] == "variant" and r["metric"] == "delta_quality")
    assert delta["value"] == -1 and delta["count"] == 2
    rate = next(r for r in summary if r["method"] == "variant" and r["metric"] == "pass_rate")
    assert rate["value"] == 0.5


def test_agreement_undefined_constants_and_swapped_identity(tmp_path):
    assert correlations([1, 1], [2, 3]) == {"pearson": None, "spearman": None}
    assert kappa([1, 1], [1, 1]) is None
    pair = {"id": "p", "left": {"method": "a"}, "right": {"method": "b"}, "choice": "LEFT"}
    write_json(tmp_path / "a.json", {"records": [pair]})
    write_json(tmp_path / "b.json", {"records": [dict(pair, left=pair["right"], right=pair["left"])]})
    write_json(
        tmp_path / "exp.json", {"experiments": [{"name": "a", "results": "a.json"}, {"name": "b", "results": "b.json"}]}
    )
    with pytest.raises(ValueError, match="different methods"):
        agreement(tmp_path / "exp.json")


def test_distribution_grouping_and_failed_sample_audit(tmp_path, monkeypatch):
    from urbanworld.evaluation import building

    seen = []

    def distribution(generated, references, names, *args):
        seen.append((generated, references))
        return {"fid": 123.0}

    monkeypatch.setattr(building, "distribution_metrics", distribution)
    rows = samples(tmp_path, ("a", "b"), 2)
    rows.append({"id": "bad", "method": "a", "image": "missing", "reference": "missing"})
    records, summary = building.quality(rows, ["fid"], "cuda", 8, 50, 42)
    assert len(seen) == 2 and all(len(generated) == 2 for generated, _ in seen)
    assert len(summary) == 2 and records[-1]["error"]


def test_cli_help_does_not_load_models():
    runner = CliRunner()
    for command in [[], ["scene"], ["building", "shape"], ["judge", "pairwise"], ["human", "prepare"]]:
        result = runner.invoke(main, ["eval", *command, "--help"])
        assert result.exit_code == 0, result.output


def test_cpu_edge_iou_end_to_end_and_missing_input(tmp_path):
    pytest.importorskip("cv2")
    from PIL import ImageDraw

    path = tmp_path / "edges.png"
    img = Image.new("RGB", (32, 32), "black")
    ImageDraw.Draw(img).rectangle((8, 8, 24, 24), fill="white")
    img.save(path)
    manifest = tmp_path / "samples.json"
    write_json(manifest, [{"id": "1", "method": "a", "image": "edges.png", "reference": "edges.png"}])
    runner = CliRunner()
    args = [
        "eval",
        "scene",
        "layout",
        "--manifest",
        str(manifest),
        "--metrics",
        "edge_iou",
        "--output",
        str(tmp_path / "out"),
        "--size",
        "32",
    ]
    result = runner.invoke(main, args)
    assert result.exit_code == 0, result.output
    saved = json.loads((tmp_path / "out/details.json").read_text())
    assert saved["records"][0]["scores"]["edge_iou"] == 1
    path.unlink()
    result = runner.invoke(main, args)
    assert result.exit_code != 0
    assert json.loads((tmp_path / "out/details.json").read_text())["metadata"]["failed"] == 1


def test_psnr_infinity_is_valid_json(tmp_path):
    save_results(tmp_path, "image", [{"id": "1", "method": "a", "scores": {"psnr": math.inf}}], {})
    text = (tmp_path / "details.json").read_text()
    assert "Infinity" not in text
    assert json.loads(text)["records"][0]["scores"]["psnr"] == "inf"


def test_identical_image_ssim(tmp_path):
    pytest.importorskip("skimage")
    from urbanworld.evaluation.metrics import ImageMetrics

    path = samples(tmp_path, ("a",), 1)[0]["image"]
    assert ImageMetrics(["ssim"], size=32)(path, path)["ssim"] == 1


def test_texture_uses_render_field(tmp_path, monkeypatch):
    from urbanworld.evaluation import building

    rows = samples(tmp_path, ("a",), 2)
    for row in rows:
        row["render"] = row["image"]
        row["image"] = "not-used.png"
    captured = []

    def metric(generated, references, *args):
        captured.extend(generated)
        return {"fid": 1.0}

    monkeypatch.setattr(building, "distribution_metrics", metric)
    records, summary = building.quality(rows, ["fid"], "cpu", 8, 50, 42, "render")
    assert len(captured) == 2 and all(Path(p).is_file() for p in captured)
    assert summary[0]["count"] == 2 and not any(r.get("error") for r in records)


def test_video_consistency_keeps_cross_batch_pairs(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    cv2 = pytest.importorskip("cv2")
    import numpy as np
    from urbanworld.evaluation.scene import consistency

    class Encoder(torch.nn.Module):
        def forward(self, images):
            colors = images.mean(dim=(-1, -2))
            return torch.cat([colors, torch.ones((len(images), 1), device=images.device)], dim=1)

    monkeypatch.setattr(torch.hub, "load", lambda *args, **kwargs: Encoder())
    path = tmp_path / "video.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 5, (32, 32))
    if not writer.isOpened():
        pytest.skip("MJPG encoder unavailable")
    for color in [0, 60, 120, 200, 255]:
        writer.write(np.full((32, 32, 3), color, dtype=np.uint8))
    writer.release()
    rows = [{"id": "v", "method": "a", "video": str(path)}]
    a = consistency(rows, "cpu", 1)[0]
    b = consistency(rows, "cpu", 3)[0]
    assert a["sampled_frames"] == b["sampled_frames"] == 5
    assert a["scores"]["dino_adjacent"] == pytest.approx(b["scores"]["dino_adjacent"], abs=1e-6)
    short = consistency(rows, "cpu", 2, max_frames=1)[0]
    assert "at least two" in short["error"]


def test_surface_sampling_is_deterministic_and_normalized(tmp_path):
    trimesh = pytest.importorskip("trimesh")
    import numpy as np
    from urbanworld.evaluation.building import sample_geometry

    mesh = trimesh.creation.box(extents=[2, 4, 6])
    mesh.apply_translation([50, 70, 90])
    path = tmp_path / "box.ply"
    mesh.export(path)
    a = sample_geometry(path, 1024, 42)
    b = sample_geometry(path, 1024, 42)
    c = sample_geometry(path, 1024, 43)
    assert a.shape == (1024, 3) and np.array_equal(a, b)
    assert not np.array_equal(a, c)
    assert np.abs(a).max() <= 0.980001
    assert np.all(np.isfinite(a))


def test_cpu_is_explicit_when_cuda_unavailable(monkeypatch):
    torch = pytest.importorskip("torch")
    from urbanworld.evaluation.metrics import select_device

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="GPU is not visible"):
        select_device("cuda")
    assert select_device("cpu").type == "cpu"
