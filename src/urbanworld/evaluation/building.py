"""Building image/texture metrics and an optional external Uni3D adapter."""

from __future__ import annotations

from collections import defaultdict

from .data import evaluate_samples, image, require_files
from .metrics import ImageMetrics, distribution_metrics, select_device


def quality(samples, names, device, batch_size, kid_subset, seed, field="image", size=1024):
    allowed = {"psnr", "ssim", "lpips", "clip_image", "fid", "kid"}
    if not names or set(names) - allowed:
        raise ValueError(f"Supported building metrics: {', '.join(sorted(allowed))}")
    paired = [name for name in names if name not in {"fid", "kid"}]
    distribution = [name for name in names if name in {"fid", "kid"}]
    metric = ImageMetrics(paired, device, size) if paired else None
    groups = defaultdict(list)

    def score(sample):
        require_files(sample, field, "reference")
        # Decode both even for distribution-only evaluation so bad files are reported per sample.
        image(sample[field])
        image(sample["reference"])
        scores = metric(sample[field], sample["reference"]) if metric else {}
        groups[sample["method"]].append(sample)
        return scores

    records = evaluate_samples(samples, score)
    extra = []
    for method, entries in sorted(groups.items()):
        if not distribution:
            continue
        try:
            values = distribution_metrics(
                [e[field] for e in entries],
                [e["reference"] for e in entries],
                distribution,
                device,
                batch_size,
                kid_subset,
                seed,
            )
            for name in distribution:
                extra.append(
                    {
                        "method": method,
                        "metric": name,
                        "value": values[name],
                        "count": len(entries),
                        "std": values.get("kid_std") if name == "kid" else None,
                    }
                )
        except ValueError as exc:
            for name in distribution:
                extra.append(
                    {"method": method, "metric": name, "value": None, "count": len(entries), "error": str(exc)}
                )
    return records, extra


def sample_geometry(path, count, seed):
    """Sample geometry with a local RNG; preserve scene transforms through trimesh's mesh loader.

    Normalize the bounding-box center to zero and longest extent to 1.96.
    Sample mesh faces proportional to area; point clouds use seeded vertex sampling.
    This explicit adapter recipe is not a claim of historical score reproduction.
    """
    import numpy as np
    import trimesh

    geometry = trimesh.load(path, force="mesh", process=False)
    vertices = np.asarray(geometry.vertices, dtype=np.float64)
    if len(vertices) == 0 or not np.isfinite(vertices).all():
        raise ValueError("Empty or non-finite geometry")
    lo, hi = vertices.min(0), vertices.max(0)
    extent = (hi - lo).max()
    if extent <= 0:
        raise ValueError("Degenerate geometry")
    vertices = (vertices - (lo + hi) / 2) * (1.96 / extent)
    rng = np.random.default_rng(seed)
    if isinstance(geometry, trimesh.Trimesh) and len(geometry.faces):
        triangles = vertices[np.asarray(geometry.faces)]
        areas = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1)
        if not areas.sum() > 0:
            raise ValueError("Mesh has no nonzero-area faces")
        chosen = triangles[rng.choice(len(triangles), count, p=areas / areas.sum())]
        u, v = rng.random((2, count))
        u = np.sqrt(u)
        points = (
            (1 - u[:, None]) * chosen[:, 0] + (u * (1 - v))[:, None] * chosen[:, 1] + (u * v)[:, None] * chosen[:, 2]
        )
    else:
        points = vertices[rng.choice(len(vertices), count, replace=len(vertices) < count)]
    return points.astype(np.float32)


class Uni3DMetric:
    """Call BAAI Uni3D's public model API with externally supplied source and weights.

    Supports the giant encoder paired with EVA02-E-14-plus. No third-party code is vendored.
    """

    def __init__(self, repo, weights, clip_weights, device):
        import importlib
        import sys
        import types
        from pathlib import Path
        from types import SimpleNamespace
        import open_clip
        import torch

        self.device = select_device(device)
        if self.device.type != "cuda":
            raise ValueError("Uni3D requires CUDA and the pointnet2_ops extension")
        model_path = Path(repo).resolve() / "models"
        if not (model_path / "uni3d.py").is_file():
            raise ValueError("--uni3d-repo must point to a BAAI Uni3D checkout")
        package_name = "_urbanworld_external_uni3d"
        if package_name in sys.modules and list(sys.modules[package_name].__path__) != [str(model_path)]:
            raise ValueError("A different Uni3D checkout is already loaded; use a fresh process")
        package = types.ModuleType(package_name)
        package.__path__ = [str(model_path)]
        sys.modules.setdefault(package_name, package)
        # Upstream losses imports its own top-level utils package even for inference.
        if "utils" in sys.modules:
            existing = getattr(sys.modules["utils"], "__file__", None)
            if not existing or Path(repo).resolve() not in Path(existing).resolve().parents:
                raise ValueError("Another top-level utils package is loaded; run Uni3D in a fresh process")
        sys.path.insert(0, str(Path(repo).resolve()))
        try:
            factory = importlib.import_module(f"{package_name}.uni3d")
        finally:
            sys.path.pop(0)
        args = SimpleNamespace(
            pc_model="eva_giant_patch14_560.m30m_ft_in22k_in1k",
            pretrained_pc="",
            drop_path_rate=0,
            pc_feat_dim=1408,
            embed_dim=1024,
            group_size=64,
            num_group=512,
            pc_encoder_dim=512,
            patch_dropout=0,
        )
        self.model = factory.create_uni3d(args)
        checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
        state = checkpoint.get("module", checkpoint.get("state_dict", checkpoint))
        state = {k.removeprefix("module."): v for k, v in state.items()}
        self.model.load_state_dict(state, strict=True)
        self.model = self.model.to(self.device).eval()
        self.clip, _, self.transform = open_clip.create_model_and_transforms("EVA02-E-14-plus", pretrained=clip_weights)
        self.clip = self.clip.to(self.device).eval()

    def __call__(self, points, reference):
        import torch

        with torch.no_grad():
            xyz = torch.from_numpy(points).unsqueeze(0).to(self.device)
            # Constant RGB keeps this metric focused on geometry rather than sampled texture.
            pc = torch.cat([xyz, torch.full_like(xyz, 100 / 255)], dim=-1)
            a = self.model.encode_pc(pc).float()
            b = self.clip.encode_image(self.transform(image(reference)).unsqueeze(0).to(self.device)).float()
            return float(torch.cosine_similarity(a, b).item())


def shape(samples, repo, weights, clip_weights, device, points, seed):
    metric = Uni3DMetric(repo, weights, clip_weights, device)

    def score(sample):
        require_files(sample, "mesh", "reference")
        return {"uni3d_i": metric(sample_geometry(sample["mesh"], points, seed), sample["reference"])}

    return evaluate_samples(samples, score)
