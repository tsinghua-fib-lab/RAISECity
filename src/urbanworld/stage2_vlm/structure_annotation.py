"""Stage 2: Structure annotation — classify building geometry from LOD1 renders via VLM."""

from __future__ import annotations

import json
import os
from concurrent import futures
from pathlib import Path

from tqdm import tqdm

from urbanworld.common.vlm import VLMClient
from urbanworld.config import get_config

PROMPT = """
Analyze the geometry of this LOD1 untextured 3D building massing.
You are giving one image: a diagonal 3D view (about 45 degree angled top-down view). This is a rough 3D model rendering of a building.
The image shows a simple white geometric volume with NO details.
Task: Classify the geometric topology and massing type using strict topological rules.

Output STRICT JSON:
{
  "footprint_shape": "rectangle | square | L-shape | U-shape | T-shape | complex_polygon | circle | Dogleg | Arc",
  "volume_typology": "tower (tall/thin) | slab (long/flat) | block (compact/cubic) | podium (wide/low) | irregular",
  "composition": "single_volume (one continuous mesh) | composite (multiple intersecting volumes) | scattered (separate parts)",
  "corner_style": "orthogonal (90-degree) | chamfered (cut flat) | curved (rounded) | obtuse (>90-degree) | mixed",
  "has_courtyard_or_void": boolean (true ONLY if there is a completely enclosed hole. Open U-shapes are false.),
  "elongation_level": "none (1:1) | medium (1:2 to 1:4) | high (1:5+)",
  "visual_description": "Strict geometric description <= 40 words (e.g., 'Thick L-shaped block with a prominent chamfered corner')."
}

Definitions for Footprint Shapes (Topological Priority):
- Rectangle/Square: Simple box. Minor chamfered corners do NOT change this classification.
- L-shape: A body with TWO arms meeting at a single corner (2 distinct ends). Includes standard 90 corners AND chamfered corners.
- Dogleg: Two wings meeting at an OBTUSE angle (>90). Looks like a boomerang or bent bar.
- U-shape: A body with THREE segments: a main bar and TWO parallel wings (forming a distinct central recess).
- T-shape: A body with THREE arms meeting at a central intersection.
- Arc: A curved shape or a series of segments forming a curve.

CRITICAL RULES:
1. IGNORE CHAMFERS: If a corner is cut flat (chamfered), treat it as a single corner point.
2. COUNT THE ENDS: L-shape/Dogleg = 2 distinct ends. U-shape = 2 parallel ends with recess between.
3. ASPECT RATIO: Focus on proportions to distinguish Tower vs Slab vs Block.
4. Refer to the top-down view primarily for footprint shape, composition, corner style, and courtyard/void detection.
5. Do not estimate floor counts. Ignore texture, color, or material details.
"""

RESPONSE_SCHEMA = {
    "name": "lod1_structure_annotation",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "footprint_shape": {
                "type": "string",
                "enum": ["rectangle", "square", "L-shape", "U-shape", "T-shape", "complex_polygon", "circle"],
            },
            "volume_typology": {
                "type": "string",
                "enum": ["tower", "slab", "block", "podium", "irregular"],
            },
            "composition": {"type": "string", "enum": ["single_volume", "composite", "scattered"]},
            "corner_style": {"type": "string", "enum": ["orthogonal", "chamfered", "curved", "obtuse", "mixed"]},
            "has_courtyard_or_void": {"type": "boolean"},
            "elongation_level": {"type": "string", "enum": ["none", "medium", "high"]},
            "visual_description": {"type": "string"},
        },
        "required": [
            "footprint_shape",
            "volume_typology",
            "composition",
            "corner_style",
            "has_courtyard_or_void",
            "elongation_level",
            "visual_description",
        ],
        "additionalProperties": False,
    },
}


def _process_building(dir_path: Path, client: VLMClient) -> None:
    three_view = dir_path / "three_view_images"
    if not three_view.exists():
        return

    out_path = three_view / "structure_annotation.json"
    if out_path.exists():
        return

    diagonal_view = three_view / "diagonal_view.png"
    if not diagonal_view.exists():
        return

    result = client.infer(
        PROMPT,
        images=[str(diagonal_view)],
        temperature=0.1,
        top_p=0.5,
        response_schema=RESPONSE_SCHEMA,
    )
    if not result:
        print(f"Annotation failed: {dir_path.name}")
        return

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)


def run(obj_save_path: str, *, max_workers: int = 32, **config_overrides) -> None:
    """Run structure annotation on all buildings."""
    cfg = get_config(**config_overrides)
    if not cfg.vlm_api_key:
        print("Error: VLM_API_KEY (or OPENROUTER_API_KEY) not set")
        return

    client = VLMClient(api_key=cfg.vlm_api_key, model=cfg.vlm_model)
    root = Path(obj_save_path)
    dirs = sorted(p for p in root.iterdir() if p.is_dir())

    with futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        list(tqdm(
            executor.map(lambda d: _process_building(d, client), dirs),
            total=len(dirs),
            desc="Annotating structures",
        ))
