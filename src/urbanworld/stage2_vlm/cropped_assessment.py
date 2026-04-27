"""Stage 2: Cropped building image quality assessment via VLM."""

from __future__ import annotations

import json
import os
from pathlib import Path

from tqdm import tqdm

from urbanworld.common.image import is_image_size_valid
from urbanworld.common.io import extract_confidence_from_filename, load_meta_info
from urbanworld.common.vlm import VLMClient
from urbanworld.config import get_config

SCORE_SCHEMA = {
    "name": "cropped_image_evaluation",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "score": {"type": "number", "description": "Evaluation score, range 0-5"},
            "reason": {"type": "string", "description": "Concise explanation for the evaluation"},
        },
        "required": ["score", "reason"],
        "additionalProperties": False,
    },
}


def _build_quality_prompt(building_desc: str) -> str:
    return f"""
IMPORTANT CONTEXT: You are evaluating a cropped building image extracted from a street view panorama.
This is a PARTIAL view of a building from a specific street-level angle.
DO NOT penalize the image for showing only part of the building - this is expected.

Building Information: {building_desc}

Evaluate the quality of this cropped image, focusing on:
1. Image Sharpness
2. Visible Portion Quality
3. Building Visibility (not severely obstructed)
4. Viewpoint Appropriateness
5. Overall Image Quality

Scoring: 5=Excellent, 4=Good, 3=Fair, 2=Poor, 1=Very Poor, 0=Unusable.
Respond in JSON with "score" (0-5) and "reason".
"""


def _build_consistency_prompt(building_desc: str) -> str:
    return f"""
You are evaluating whether a cropped street view image is consistent with the building metadata.
This is a PARTIAL view - evaluate based on what IS visible, not what is missing.

Building Metadata: {building_desc}

Evaluate consistency: does the visible portion look like it belongs to this type of building?
Scoring: 5=Highly consistent, 4=Mostly consistent, 3=Partially consistent, 2=Unlikely, 1=Inconsistent, 0=Wrong building.
Respond in JSON with "score" (0-5) and "reason".
"""


def _process_building(dir_path: str, client: VLMClient) -> None:
    cropped_dir = os.path.join(dir_path, "cropped_building")
    if not os.path.isdir(cropped_dir):
        return

    output_path = os.path.join(cropped_dir, "assessment_results.json")
    if os.path.exists(output_path):
        return

    meta = load_meta_info(dir_path)
    if meta is None:
        return

    # Build description
    parts = [f"Building type: {meta.get('building_type', 'unknown')}"]
    gh = meta.get("gable_height")
    if gh is not None:
        parts.append(f"height: ~{gh:.1f}m")
    elif meta.get("calculated_height"):
        parts.append(f"est. height: ~{meta['calculated_height']:.1f}m")
    building_desc = ", ".join(parts)

    # 3D reference image
    three_view_dir = os.path.join(dir_path, "three_view_images")
    ref_image = os.path.join(three_view_dir, "diagonal_view.png")
    if not os.path.exists(ref_image):
        ref_image = None

    evaluations = []
    for fname in sorted(os.listdir(cropped_dir)):
        if not fname.lower().endswith((".png", ".jpg", ".jpeg")):
            continue
        img_path = os.path.join(cropped_dir, fname)
        if not is_image_size_valid(img_path):
            continue

        images = [img_path]
        if ref_image:
            images.append(ref_image)

        quality = client.infer(
            _build_quality_prompt(building_desc),
            images=images,
            temperature=0.3,
            response_schema=SCORE_SCHEMA,
        )
        consistency = client.infer(
            _build_consistency_prompt(building_desc),
            images=images,
            temperature=0.3,
            response_schema=SCORE_SCHEMA,
        )

        detection_conf = extract_confidence_from_filename(fname)
        evaluations.append({
            "filename": fname,
            "detection_confidence": detection_conf,
            "quality": quality,
            "consistency": consistency,
        })

    if evaluations:
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump({"evaluations": evaluations}, f, indent=2, ensure_ascii=False)


def run(obj_save_path: str, *, max_workers: int = 16, **config_overrides) -> None:
    """Run cropped image assessment on all buildings."""
    cfg = get_config(**config_overrides)
    if not cfg.vlm_api_key:
        print("Error: VLM_API_KEY (or OPENROUTER_API_KEY) not set")
        return

    client = VLMClient(api_key=cfg.vlm_api_key, model=cfg.vlm_model)
    root = Path(obj_save_path)
    dirs = sorted(str(p) for p in root.iterdir() if p.is_dir())

    for d in tqdm(dirs, desc="Assessing crops"):
        _process_building(d, client)
