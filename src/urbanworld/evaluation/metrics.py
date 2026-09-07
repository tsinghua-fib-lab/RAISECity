"""Image metrics with lazy neural dependencies and explicit preprocessing."""

from __future__ import annotations

import subprocess

from .data import image


def select_device(requested="cuda"):
    import torch

    if requested == "cpu":
        return torch.device("cpu")
    if not requested.startswith("cuda"):
        raise ValueError("device must be cpu, cuda, or cuda:N")
    if not torch.cuda.is_available():
        raise RuntimeError(
            "GPU is not visible in this sandbox; I cannot validate CUDA execution here. "
            "Use a GPU-visible environment, or explicitly select --device cpu for supported metrics."
        )
    if requested == "cuda":
        # Only select among GPUs visible to torch; never reinterpret CUDA_VISIBLE_DEVICES indices.
        import os

        if not os.environ.get("CUDA_VISIBLE_DEVICES"):
            try:
                output = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.free", "--format=csv,noheader,nounits"],
                    text=True,
                    stderr=subprocess.DEVNULL,
                    timeout=5,
                )
                candidates = [tuple(map(int, line.split(","))) for line in output.splitlines()]
                candidates = [c for c in candidates if c[0] < torch.cuda.device_count()]
                if candidates:
                    requested = f"cuda:{min(candidates, key=lambda c: (c[1], -c[2]))[0]}"
            except (OSError, ValueError, subprocess.SubprocessError):
                pass
    device = torch.device(requested)
    torch.cuda.set_device(device)
    return device


class ImageMetrics:
    def __init__(self, names, device="cuda", size=1024, edge_threshold=50):
        allowed = {"psnr", "ssim", "lpips", "clip_image", "edge_iou"}
        if not names or set(names) - allowed:
            raise ValueError(f"Supported paired metrics: {', '.join(sorted(allowed))}")
        self.names, self.size, self.edge_threshold = names, size, edge_threshold
        self.device = select_device(device) if set(names) & {"lpips", "clip_image"} else None
        if "lpips" in names:
            import lpips
            from torchvision import transforms

            self.lpips = lpips.LPIPS(net="alex").to(self.device).eval()
            self.transform = transforms.Compose(
                [transforms.Resize((224, 224)), transforms.ToTensor(), transforms.Normalize([0.5] * 3, [0.5] * 3)]
            )
        if "clip_image" in names:
            import clip

            self.clip, self.clip_transform = clip.load("ViT-B/32", device=self.device)
            self.clip.eval()

    def __call__(self, generated, reference):
        import numpy as np
        from PIL import Image

        a, b = image(generated), image(reference)
        scores = {}
        if set(self.names) & {"psnr", "ssim", "edge_iou"}:
            import cv2

            aa = np.asarray(a.resize((self.size, self.size), Image.Resampling.BICUBIC))
            bb = np.asarray(b.resize((self.size, self.size), Image.Resampling.BICUBIC))
            gray_a, gray_b = (cv2.cvtColor(x, cv2.COLOR_RGB2GRAY) for x in (aa, bb))
            if "psnr" in self.names:
                from skimage.metrics import peak_signal_noise_ratio

                scores["psnr"] = float(peak_signal_noise_ratio(aa, bb, data_range=255))
            if "ssim" in self.names:
                from skimage.metrics import structural_similarity

                scores["ssim"] = float(structural_similarity(gray_a, gray_b, data_range=255))
            if "edge_iou" in self.names:
                x, y = (cv2.Canny(g, self.edge_threshold, 2 * self.edge_threshold) > 0 for g in (gray_a, gray_b))
                union = np.logical_or(x, y).sum()
                scores["edge_iou"] = float(np.logical_and(x, y).sum() / union) if union else 0.0
        if self.device is not None:
            import torch

            with torch.no_grad():
                if "lpips" in self.names:
                    x, y = (self.transform(p).unsqueeze(0).to(self.device) for p in (a, b))
                    scores["lpips"] = float(self.lpips(x, y).item())
                if "clip_image" in self.names:
                    features = self.clip.encode_image(
                        torch.stack([self.clip_transform(p) for p in (a, b)]).to(self.device)
                    )
                    scores["clip_image"] = float(torch.cosine_similarity(features[0:1], features[1:2]).item())
        return scores


def distribution_metrics(generated, references, names, device="cuda", batch_size=8, kid_subset=50, seed=42):
    if len(generated) < 2 or len(references) < 2:
        raise ValueError("FID/KID require at least two real and two generated images")
    if "kid" in names and min(len(generated), len(references)) < kid_subset:
        raise ValueError(f"KID subset {kid_subset} exceeds sample count; explicitly reduce --kid-subset")
    import torch
    from torchvision import transforms

    selected = select_device(device)
    metrics = {}
    if "fid" in names:
        from torchmetrics.image.fid import FrechetInceptionDistance

        metrics["fid"] = FrechetInceptionDistance(feature=2048).to(selected)
    if "kid" in names:
        from torchmetrics.image.kid import KernelInceptionDistance

        metrics["kid"] = KernelInceptionDistance(subset_size=kid_subset).to(selected)
    transform = transforms.Compose([transforms.Resize((299, 299)), transforms.ToTensor()])
    with (
        torch.no_grad(),
        torch.random.fork_rng(
            devices=[selected.index or torch.cuda.current_device()] if selected.type == "cuda" else []
        ),
    ):
        torch.manual_seed(seed)
        for paths, real in ((references, True), (generated, False)):
            for offset in range(0, len(paths), batch_size):
                batch = torch.stack([transform(image(p)) for p in paths[offset : offset + batch_size]])
                batch = (batch * 255).to(device=selected, dtype=torch.uint8)
                for metric in metrics.values():
                    metric.update(batch, real=real)
        result = {}
        for name, metric in metrics.items():
            value = metric.compute()
            if name == "kid":
                result["kid"], result["kid_std"] = (float(v.item()) for v in value)
            else:
                result[name] = float(value.item())
    return result
