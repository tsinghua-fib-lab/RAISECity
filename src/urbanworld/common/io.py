"""I/O helpers for building metadata, structure annotations, and assessment results."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional, Tuple


def load_meta_info(dir_path: str) -> Optional[dict]:
    """Load building meta_info.json, preferring the updated_data/ version."""
    for candidate in ("updated_data/meta_info.json", "meta_info.json"):
        p = os.path.join(dir_path, candidate)
        if os.path.exists(p):
            try:
                with open(p, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception as e:
                print(f"Warning: failed to load {p}: {e}")
    return None


def get_building_location(dir_path: str) -> Optional[Tuple[float, float]]:
    """Return (center_lat, center_lon) from a building's meta_info.json, or None."""
    meta = load_meta_info(dir_path)
    if meta is None:
        return None
    lat = meta.get("center_lat")
    lon = meta.get("center_lon")
    if lat is not None and lon is not None:
        return (float(lat), float(lon))
    return None


def load_structure_annotation(dir_path: str) -> Optional[dict]:
    """Load structure_annotation.json from three_view_images/ subdirectory."""
    p = os.path.join(dir_path, "three_view_images", "structure_annotation.json")
    if not os.path.exists(p):
        return None
    try:
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        print(f"Warning: failed to load structure annotation: {e}")
        return None


def load_assessment_results(cropped_dir: str) -> dict:
    """Load assessment_results.json and return a dict keyed by filename."""
    p = os.path.join(cropped_dir, "assessment_results.json")
    if not os.path.exists(p):
        return {}
    try:
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        return {
            item["filename"]: item
            for item in data.get("evaluations", [])
            if item.get("filename")
        }
    except Exception as e:
        print(f"Warning: failed to load assessment results: {e}")
        return {}


def extract_confidence_from_filename(filename: str) -> float:
    """Extract the confidence value from a filename like ``img_conf0.123.png``.

    Returns 0.0 if no confidence suffix is found.
    """
    try:
        if "_conf" in filename:
            conf_idx = filename.find("_conf")
            conf_part = filename[conf_idx + 5:]
            # Remove file extension (find last dot)
            dot_idx = conf_part.rfind(".")
            if dot_idx != -1:
                conf_str = conf_part[:dot_idx]
            else:
                conf_str = conf_part
            return float(conf_str)
    except (ValueError, IndexError):
        pass
    return 0.0


def save_json(data: object, path: str, *, ensure_ascii: bool = False, indent: int = 4) -> None:
    """Write JSON data to a file, creating parent dirs as needed."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=indent, ensure_ascii=ensure_ascii)
