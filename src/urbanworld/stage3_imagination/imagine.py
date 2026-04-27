"""Stage 3: VLM-based building facade imagination from street views and structure annotations."""

from __future__ import annotations

import json
import os
from pathlib import Path

from tqdm import tqdm

from urbanworld.common.image import encode_image_to_base64, is_image_size_valid, list_image_files
from urbanworld.common.io import (
    extract_confidence_from_filename,
    load_assessment_results,
    load_meta_info,
    load_structure_annotation,
)
from urbanworld.common.vlm import VLMClient
from urbanworld.config import get_config


def _build_structure_prompt(annotation: dict | None) -> str:
    """Convert structure annotation into a textual description for the prompt."""
    if not annotation:
        return ""

    shape_map = {
        "rectangle": "rectangular", "square": "square", "L-shape": "L-shaped",
        "U-shape": "U-shaped", "T-shape": "T-shaped", "complex_polygon": "complex polygonal",
        "circle": "circular", "Dogleg": "dogleg-shaped", "Arc": "arc-shaped",
    }
    volume_map = {
        "tower": "a tall, thin tower form", "slab": "an elongated slab form",
        "block": "a compact, cubic block form", "podium": "a wide, low podium form",
        "irregular": "an irregular form",
    }

    parts = []
    footprint = annotation.get("footprint_shape", "unknown")
    parts.append(f"The building has a {shape_map.get(footprint, footprint)} footprint")

    volume = annotation.get("volume_typology", "unknown")
    if volume in volume_map:
        parts.append(f"with {volume_map[volume]}")

    visual_desc = annotation.get("visual_description", "")
    if visual_desc:
        parts.append(f"Description: {visual_desc}")

    return ". ".join(parts) + "."


def _select_best_images(dir_path: str, max_images: int = 3) -> list[str]:
    """Select the best cropped building images based on assessment scores and confidence."""
    cropped_dir = os.path.join(dir_path, "cropped_building")
    if not os.path.isdir(cropped_dir):
        return []

    assessment = load_assessment_results(cropped_dir)
    images = list_image_files(cropped_dir)

    scored = []
    for img_path in images:
        fname = os.path.basename(img_path)
        conf = extract_confidence_from_filename(fname)
        assess_data = assessment.get(fname, {})
        quality_score = assess_data.get("quality", {}).get("score", 0)
        total_score = conf + quality_score * 0.2
        scored.append((img_path, total_score))

    scored.sort(key=lambda x: x[1], reverse=True)
    return [s[0] for s in scored[:max_images]]


def _process_building(dir_path: str, client: VLMClient) -> None:
    output_dir = os.path.join(dir_path, "building_imagine_images")
    if os.path.isdir(output_dir) and os.listdir(output_dir):
        return

    meta = load_meta_info(dir_path)
    if meta is None:
        return

    annotation = load_structure_annotation(dir_path)
    structure_desc = _build_structure_prompt(annotation)

    ref_images = _select_best_images(dir_path, max_images=3)
    if not ref_images:
        return

    # Build the imagination prompt
    height_info = ""
    gh = meta.get("gable_height") or meta.get("calculated_height")
    if gh:
        height_info = f" The building is approximately {gh:.0f} meters tall."

    prompt = (
        f"Based on the reference street view image(s) of this building, "
        f"generate a clean, detailed architectural visualization of the complete building facade. "
        f"{structure_desc}{height_info} "
        f"The output should be a photorealistic building image suitable for 3D texture generation."
    )

    os.makedirs(output_dir, exist_ok=True)

    response = client.generate_image(
        prompt,
        images=ref_images,
        temperature=0.8,
    )

    if response:
        result_path = os.path.join(output_dir, "imagination_result.json")
        with open(result_path, "w", encoding="utf-8") as f:
            json.dump({"prompt": prompt, "response": response}, f, indent=2, ensure_ascii=False)


def run(obj_save_path: str, *, max_workers: int = 12, **config_overrides) -> None:
    """Run building imagination on all buildings."""
    cfg = get_config(**config_overrides)
    if not cfg.vlm_api_key:
        print("Error: VLM_API_KEY (or OPENROUTER_API_KEY) not set")
        return

    client = VLMClient(api_key=cfg.vlm_api_key, model=cfg.vlm_model)
    root = Path(obj_save_path)
    dirs = sorted(str(p) for p in root.iterdir() if p.is_dir())

    for d in tqdm(dirs, desc="Imagining buildings"):
        try:
            _process_building(d, client)
        except Exception as e:
            print(f"Error: {d}: {e}")
