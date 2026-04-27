"""Stage 3: VLM reflection — evaluate generated building images."""

from __future__ import annotations

import json
import os
from pathlib import Path

from tqdm import tqdm

from urbanworld.common.image import list_image_files
from urbanworld.common.io import load_structure_annotation
from urbanworld.common.vlm import VLMClient
from urbanworld.config import get_config

EVALUATION_SCHEMA = {
    "name": "building_image_evaluation",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "score": {"type": "number", "description": "Evaluation score from 0 to 5"},
            "reason": {"type": "string", "description": "Concise explanation for the given score"},
        },
        "required": ["score", "reason"],
        "additionalProperties": False,
    },
}


def _process_building(dir_path: str, client: VLMClient) -> None:
    gen_dir = os.path.join(dir_path, "building_imagine_images")
    if not os.path.isdir(gen_dir) or not os.listdir(gen_dir):
        return

    output_path = os.path.join(dir_path, "reflection_results.json")
    if os.path.exists(output_path):
        return

    images = list_image_files(gen_dir)
    if not images:
        return

    gen_image = images[0]

    # Get reference images from cropped_building
    cropped_dir = os.path.join(dir_path, "cropped_building")
    cropped_images = list_image_files(cropped_dir) if os.path.isdir(cropped_dir) else []

    annotation = load_structure_annotation(dir_path)
    annotation_desc = ""
    if annotation:
        annotation_desc = f" Structure: {annotation.get('visual_description', '')}"

    prompt = (
        f"Evaluate this generated building image for quality and consistency.{annotation_desc}\n\n"
        "Score 0-5 based on:\n"
        "1. Architectural realism and detail quality\n"
        "2. Consistency with reference images (if provided)\n"
        "3. Texture and material quality\n"
        "4. Overall visual coherence\n"
        "Respond with JSON: {\"score\": number, \"reason\": string}"
    )

    eval_images = [gen_image] + cropped_images[:2]

    result = client.infer(
        prompt,
        images=eval_images,
        temperature=0.6,
        response_schema=EVALUATION_SCHEMA,
    )

    if result:
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)


def run(obj_save_path: str, *, max_workers: int = 16, **config_overrides) -> None:
    """Run reflection evaluation on all generated building images."""
    cfg = get_config(**config_overrides)
    if not cfg.vlm_api_key:
        print("Error: VLM_API_KEY (or OPENROUTER_API_KEY) not set")
        return

    client = VLMClient(api_key=cfg.vlm_api_key, model=cfg.vlm_model)
    root = Path(obj_save_path)
    dirs = sorted(str(p) for p in root.iterdir() if p.is_dir())

    for d in tqdm(dirs, desc="Reflecting"):
        try:
            _process_building(d, client)
        except Exception as e:
            print(f"Error: {d}: {e}")
