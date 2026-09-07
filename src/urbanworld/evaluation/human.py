"""Reproducible blinded sampling and transparent annotation aggregation."""

from __future__ import annotations

import csv
import itertools
import random
import shutil
from collections import defaultdict
from pathlib import Path

from .data import require_files, write_json


def build_pairs(samples, strategy="arena", candidate=None, count=20, seed=42):
    pools = defaultdict(list)
    for sample in sorted(samples, key=lambda s: (s["method"], s["id"])):
        require_files(sample, "image")
        pools[sample["method"]].append(sample)
    if len(pools) < 2:
        raise ValueError("Pairwise evaluation needs at least two methods")
    if strategy == "candidate":
        if candidate not in pools:
            raise ValueError("--candidate must name a method in the manifest")
        matchups = [(candidate, m) for m in sorted(pools) if m != candidate]
    else:
        matchups = list(itertools.combinations(sorted(pools), 2))
    rng, pairs = random.Random(seed), []
    for a, b in matchups:
        total = len(pools[a]) * len(pools[b])
        if total < count:
            raise ValueError(f"{a} vs {b}: only {total} unique image pairs, requested {count}")
        for index in rng.sample(range(total), count):
            left, right = pools[a][index // len(pools[b])], pools[b][index % len(pools[b])]
            if rng.random() < 0.5:
                left, right = right, left
            pairs.append({"id": f"p{len(pairs) + 1:06d}", "left": dict(left), "right": dict(right)})
    rng.shuffle(pairs)
    for index, pair in enumerate(pairs, 1):
        pair["id"] = f"p{index:06d}"
    return pairs


def prepare(samples, output, mode, strategy, candidate, count, seed):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Human-evaluation output must be empty; refusing to replace an existing mapping")
    if mode == "pairwise":
        rows = build_pairs(samples, strategy, candidate, count, seed)
    else:
        pools = defaultdict(list)
        for sample in sorted(samples, key=lambda s: (s["method"], s["id"])):
            require_files(sample, "image")
            pools[sample["method"]].append(sample)
        rng, rows = random.Random(seed), []
        for method, pool in sorted(pools.items()):
            if count > len(pool):
                raise ValueError(f"{method}: requested {count} images but only {len(pool)} available")
            rows.extend(dict(s, source_id=s["id"]) for s in rng.sample(pool, count))
        rng.shuffle(rows)
        rows = [dict(row, id=f"i{i:06d}") for i, row in enumerate(rows, 1)]
    (output / "assets").mkdir(parents=True, exist_ok=True)
    template = []
    for row in rows:
        record = {"id": row["id"], "annotator": ""}
        entries = [("left", row["left"]), ("right", row["right"])] if mode == "pairwise" else [("image", row)]
        for side, entry in entries:
            source = Path(entry["image"])
            destination = Path("assets") / f"{row['id']}_{side}{source.suffix.lower()}"
            shutil.copyfile(source, output / destination)
            entry["image"] = str(destination)
            record[side] = str(destination)
        record["choice" if mode == "pairwise" else "score"] = ""
        template.append(record)
    write_json(
        output / "manifest.json",
        {
            "pairs" if mode == "pairwise" else "samples": rows,
            "sampling": {"seed": seed, "count": count, "strategy": strategy, "candidate": candidate, "mode": mode},
        },
    )
    with (output / "annotation_template.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(template[0]))
        writer.writeheader()
        writer.writerows(template)
    (output / "INSTRUCTIONS.txt").write_text(
        "Share only assets/, annotation_template.csv and this file with annotators.\n"
        "Keep manifest.json private: it identifies methods.\n"
        "Enter an annotator identifier and score (0-10), or choice A (left), B (right), TIE.\n"
        "Use one CSV per annotator. Leave unanswered entries blank.\n",
        encoding="utf-8",
    )
    return rows


def read_annotations(path, ids, mode):
    path = Path(path)
    files = sorted(path.rglob("*.csv")) if path.is_dir() else [path]
    values, seen = [], set()
    for file in files:
        with file.open(newline="", encoding="utf-8-sig") as stream:
            for row in csv.DictReader(stream):
                raw = row.get("choice" if mode == "pairwise" else "score", "").strip()
                if not raw:
                    continue
                identifier = row.get("id", "").strip()
                annotator = row.get("annotator", "").strip() or str(
                    file.relative_to(path) if path.is_dir() else file.name
                )
                key = (annotator, identifier)
                if identifier not in ids:
                    raise ValueError(f"Unknown annotation id {identifier} in {file.name}")
                if key in seen:
                    raise ValueError(f"Duplicate annotation: {key}")
                seen.add(key)
                if mode == "pairwise":
                    value = {"A": "LEFT", "B": "RIGHT", "TIE": "TIE"}.get(raw.upper())
                    if value is None:
                        raise ValueError(f"Invalid choice for {identifier}: {raw}")
                else:
                    value = float(raw)
                    if not 0 <= value <= 10:
                        raise ValueError(f"Score outside [0, 10] for {identifier}")
                values.append({"id": identifier, "annotator": annotator, "value": value})
    if not values:
        raise ValueError("No completed annotations found")
    return values


def pairwise_summary(records):
    counts = defaultdict(lambda: {"wins": 0, "losses": 0, "ties": 0, "invalid": 0})
    for record in records:
        left, right = record["left"]["method"], record["right"]["method"]
        choice = record.get("choice")
        for method, opponent, winning in ((left, right, "LEFT"), (right, left, "RIGHT")):
            outcome = (
                "invalid"
                if choice not in {"LEFT", "RIGHT", "TIE"}
                else ("ties" if choice == "TIE" else "wins" if choice == winning else "losses")
            )
            for key in ((method, opponent), (method, "__all__")):
                counts[key][outcome] += 1
    result = []
    for (method, opponent), values in sorted(counts.items()):
        n = values["wins"] + values["losses"] + values["ties"]
        result.append(
            {
                "method": method,
                "opponent": opponent,
                "metric": "win_rate",
                "value": values["wins"] / n if n else None,
                "preference_rate": (values["wins"] + 0.5 * values["ties"]) / n if n else None,
                "count": n,
                **values,
            }
        )
    return result


def analyze(rows, annotation_path, mode):
    lookup = {row["id"]: row for row in rows}
    if len(lookup) != len(rows):
        raise ValueError("Human manifests need globally unique ids; use human prepare first")
    annotations = read_annotations(annotation_path, set(lookup), mode)
    records = []
    for annotation in annotations:
        row = lookup[annotation["id"]]
        record = {"id": annotation["id"], "annotator": annotation["annotator"], "scores": {}}
        if mode == "pairwise":
            record.update(left=row["left"], right=row["right"], choice=annotation["value"])
        else:
            record.update(method=row["method"], scores={"human_score": annotation["value"]})
        records.append(record)
    extra = pairwise_summary(records) if mode == "pairwise" else []
    return records, extra
