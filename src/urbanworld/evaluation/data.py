"""Small manifest and result helpers; no experiment-specific paths or labels."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from statistics import mean, stdev


PATH_FIELDS = {"image", "reference", "render", "mesh", "video"}


def read_json(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def _resolve(row, base):
    row = dict(row)
    for key in PATH_FIELDS:
        if key in row:
            if not isinstance(row[key], str) or not row[key]:
                raise ValueError(f"{key} must be a nonempty path string")
            row[key] = str((base / row[key]).resolve())
    if "references" in row:
        if not isinstance(row["references"], list) or not all(isinstance(p, str) and p for p in row["references"]):
            raise ValueError("references must be a list of path strings")
        row["references"] = [str((base / p).resolve()) for p in row["references"]]
    return row


def load_manifest(path, kind="samples"):
    base = Path(path).resolve().parent
    data = read_json(path)
    rows = data if isinstance(data, list) else data.get(kind) if isinstance(data, dict) else None
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"Manifest must contain a nonempty {kind} list")
    result, seen = [], set()
    for row in rows:
        if (
            not isinstance(row, dict)
            or not isinstance(row.get("id"), (str, int))
            or isinstance(row.get("id"), bool)
            or str(row.get("id")) == ""
        ):
            raise ValueError("Each entry needs an id")
        row = dict(row, id=str(row["id"]))
        if kind == "pairs":
            for side in ("left", "right"):
                if (
                    not isinstance(row.get(side), dict)
                    or not isinstance(row[side].get("method"), str)
                    or not row[side]["method"]
                    or row[side]["method"] == "__all__"
                ):
                    raise ValueError(f"Pair {row['id']} needs {side}.method and {side}.image")
                row[side] = _resolve(row[side], base)
                if not row[side].get("image"):
                    raise ValueError(f"Pair {row['id']} needs {side}.image")
            if row["left"]["method"] == row["right"]["method"]:
                raise ValueError("Pairwise comparisons require different methods")
            key = row["id"]
        else:
            if not isinstance(row.get("method"), str) or not row["method"] or row["method"] == "__all__":
                raise ValueError(f"Sample {row['id']} needs a method")
            row = _resolve(row, base)
            key = (row["method"], row["id"])
        if key in seen:
            raise ValueError(f"Duplicate entry: {key}")
        seen.add(key)
        result.append(row)
    return result


def require_files(row, *fields):
    for key in fields:
        path = row.get(key)
        if not path or not Path(path).is_file():
            raise ValueError(f"Sample {row.get('id')}: missing file for {key}: {path}")


def image(path):
    from PIL import Image

    with Image.open(path) as source:
        return source.convert("RGB")


def fingerprint(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@lru_cache(maxsize=1)
def versions():
    from importlib.metadata import PackageNotFoundError, version

    result = {}
    for name in (
        "urbanworld",
        "numpy",
        "Pillow",
        "torch",
        "torchvision",
        "torchmetrics",
        "torch-fidelity",
        "lpips",
        "clip",
        "open-clip-torch",
        "scikit-image",
        "opencv-python",
        "timm",
        "trimesh",
    ):
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            pass
    return result


def clean_json(value):
    # PSNR can legitimately be +infinity. Keep JSON standards-compliant.
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {k: clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json(v) for v in value]
    return value


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(
        json.dumps(clean_json(value), indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    temp.replace(path)


def summarize(records):
    groups = defaultdict(list)
    for record in records:
        for metric, value in record.get("scores", {}).items():
            groups[record["method"], metric].append(value)
    rows = []
    for (method, metric), values in sorted(groups.items()):
        finite = all(math.isfinite(v) for v in values)
        rows.append(
            {
                "method": method,
                "metric": metric,
                "value": mean(values),
                "std": stdev(values) if len(values) > 1 and finite else None,
                "count": len(values),
            }
        )
    return rows


def save_results(output, task, records, parameters, extra=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    summary = summarize(records) + (extra or [])
    metadata = {
        "task": task,
        "parameters": parameters,
        "count": len(records),
        "failed": sum(bool(r.get("error")) for r in records),
        "failed_aggregates": sum(bool(r.get("error")) for r in extra or []),
        "software": versions(),
        "version": 1,
    }
    import sys

    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_initialized():
        metadata["cuda_device"] = torch.cuda.current_device()
    write_json(output / "details.json", {"metadata": metadata, "records": records, "summary": summary})
    fields = sorted({key for row in summary for key in row}) or ["method", "metric", "value", "count"]
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(clean_json(summary))
    return metadata


def evaluate_samples(samples, evaluator):
    records = []
    for sample in samples:
        record = {
            "id": sample["id"],
            "method": sample["method"],
            "scores": {},
            "inputs": {k: sample[k] for k in PATH_FIELDS | {"references"} if k in sample},
        }
        try:
            record["scores"] = evaluator(sample)
        except (OSError, ValueError) as exc:
            record["error"] = str(exc)
        records.append(record)
    return records
