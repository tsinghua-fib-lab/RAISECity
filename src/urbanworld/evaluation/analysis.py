"""Paired experiment comparisons and sample-aligned human/VLM agreement."""

import math
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean

from .data import read_json


def load_experiments(manifest):
    config = read_json(manifest)
    experiments = config.get("experiments", [])
    if len(experiments) < 2:
        raise ValueError("Provide at least two experiments, each with name and results")
    result = {}
    for entry in experiments:
        name = entry["name"]
        if name in result:
            raise ValueError(f"Duplicate experiment name: {name}")
        records = read_json(Path(manifest).resolve().parent / entry["results"])["records"]
        if "method" in entry:
            records = [r for r in records if r.get("method") == entry["method"]]
        if "annotator" in entry:
            records = [r for r in records if r.get("annotator") == entry["annotator"]]
        if not records:
            raise ValueError(f"No records selected for experiment {name}")
        result[name] = records
    return config, result


def compare(manifest, dimensions=None, baseline=None, threshold=4):
    config, experiments = load_experiments(manifest)
    baseline = baseline or config.get("baseline")
    if baseline not in experiments:
        raise ValueError("Specify a baseline experiment")
    dimensions = dimensions or config.get("dimensions")
    if not dimensions or not isinstance(dimensions, list):
        raise ValueError("Specify dimensions to compare in the manifest")
    lookup = {}
    for name, records in experiments.items():
        values = {}
        for record in records:
            if record.get("error"):
                continue
            scores = record.get("scores", {})
            if not all(
                k in scores
                and not isinstance(scores[k], bool)
                and isinstance(scores[k], (int, float))
                and math.isfinite(scores[k])
                for k in dimensions
            ):
                continue
            identifier = str(record["id"])
            if identifier in values:
                raise ValueError(f"Duplicate sample {identifier} in {name}; select one method per experiment")
            values[identifier] = scores
        lookup[name] = values
    shared = sorted(set.intersection(*(set(v) for v in lookup.values())))
    if not shared:
        raise ValueError("No common valid samples across experiments")
    records, summary = [], []
    for name, values in lookup.items():
        for identifier in shared:
            scores = {k: values[identifier][k] for k in dimensions}
            records.append(
                {
                    "id": identifier,
                    "method": name,
                    "scores": scores,
                    "delta": {k: scores[k] - lookup[baseline][identifier][k] for k in dimensions},
                }
            )
        summary.append(
            {
                "method": name,
                "metric": "pass_rate",
                "count": len(shared),
                "value": mean(all(values[i][k] >= threshold for k in dimensions) for i in shared),
            }
        )
        for key in dimensions:
            deltas = [values[i][key] - lookup[baseline][i][key] for i in shared]
            summary.append(
                {
                    "method": name,
                    "metric": f"delta_{key}",
                    "value": mean(deltas),
                    "count": len(deltas),
                    "lower": sum(d < 0 for d in deltas),
                    "equal": sum(d == 0 for d in deltas),
                    "higher": sum(d > 0 for d in deltas),
                }
            )
    params = {
        "baseline": baseline,
        "dimensions": dimensions,
        "threshold": threshold,
        "sample_policy": "intersection",
        "original_counts": {k: len(v) for k, v in lookup.items()},
        "note": "Pass means ALL selected dimensions >= threshold; choose higher-is-better scores only.",
    }
    return records, summary, params


def correlations(a, b):
    if len(a) < 2 or len(set(a)) < 2 or len(set(b)) < 2:
        return {"pearson": None, "spearman": None}
    from scipy.stats import pearsonr, spearmanr

    return {"pearson": float(pearsonr(a, b)[0]), "spearman": float(spearmanr(a, b)[0])}


def kappa(a, b):
    if not a:
        return None
    ca, cb = Counter(a), Counter(b)
    observed = sum(x == y for x, y in zip(a, b)) / len(a)
    expected = sum(ca[k] * cb[k] for k in ca.keys() | cb.keys()) / len(a) ** 2
    return (observed - expected) / (1 - expected) if expected < 1 else None


def agreement(manifest, metric="vlm_score"):
    _, experiments = load_experiments(manifest)
    groups = {}
    identities = {}
    for name, records in experiments.items():
        samples = defaultdict(list)
        for row in records:
            if row.get("error"):
                continue
            identifier = str(row["id"])
            if "left" in row:
                identity = (row["left"]["method"], row["right"]["method"])
                value = {"LEFT": 1, "RIGHT": 0, "TIE": 0.5}.get(row.get("choice"))
            else:
                identity = (row["method"],)
                value = row.get("scores", {}).get(metric)
                if value is None:
                    value = row.get("scores", {}).get("human_score")
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"Non-finite or invalid agreement score for {identifier}")
            if identifier in identities and identities[identifier] != identity:
                raise ValueError(f"Sample {identifier} refers to different methods/orders; align manifests first")
            identities[identifier] = identity
            samples[identifier].append(value)
        groups[name] = samples
    records, summary = [], []
    for a, b in combinations(groups, 2):
        shared = sorted(groups[a].keys() & groups[b].keys())
        if not shared:
            raise ValueError(f"No shared valid sample IDs between {a} and {b}")
        av = [mean(groups[a][i]) for i in shared]
        bv = [mean(groups[b][i]) for i in shared]
        stats = correlations(av, bv)
        if shared and all(len(identities[i]) == 2 for i in shared):

            def majority(values):
                counts = Counter(values)
                top = max(counts.values())
                winners = [k for k, count in counts.items() if count == top]
                return winners[0] if len(winners) == 1 else 0.5

            aa = [majority(groups[a][i]) for i in shared]
            bb = [majority(groups[b][i]) for i in shared]
            stats.update(agreement=mean(x == y for x, y in zip(aa, bb)), cohen_kappa=kappa(aa, bb))
        for name, value in stats.items():
            summary.append({"method": f"{a} vs {b}", "metric": name, "value": value, "count": len(shared)})
        records.append({"id": f"{a} vs {b}", "scores": {}, "shared_ids": shared, "left_values": av, "right_values": bv})
    return (
        records,
        summary,
        {"metric": metric, "alignment": "sample id and method identity; human score averaged per id"},
    )
