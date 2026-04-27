"""Stage 3: Reflect and regenerate — iteratively improve generated building images."""

from __future__ import annotations

import json
import os
from pathlib import Path

from tqdm import tqdm

from urbanworld.common.image import list_image_files
from urbanworld.common.io import load_structure_annotation
from urbanworld.common.vlm import VLMClient
from urbanworld.config import get_config

SCORE_THRESHOLD = 3
MAX_ATTEMPTS = 5


def _process_building(dir_path: str, client: VLMClient) -> None:
    gen_dir = os.path.join(dir_path, "building_imagine_images")
    output_dir = os.path.join(dir_path, "gen_images_regen")

    if os.path.isdir(output_dir) and os.listdir(output_dir):
        return

    if not os.path.isdir(gen_dir) or not os.listdir(gen_dir):
        return

    reflection_path = os.path.join(dir_path, "reflection_results.json")
    if not os.path.exists(reflection_path):
        return

    with open(reflection_path, "r") as f:
        reflection = json.load(f)

    score = reflection.get("score", 0)
    if score >= SCORE_THRESHOLD:
        return  # Already good enough

    reason = reflection.get("reason", "")
    annotation = load_structure_annotation(dir_path)
    annotation_desc = ""
    if annotation:
        annotation_desc = f" Structure: {annotation.get('visual_description', '')}"

    images = list_image_files(gen_dir)
    if not images:
        return

    cropped_dir = os.path.join(dir_path, "cropped_building")
    cropped_images = list_image_files(cropped_dir) if os.path.isdir(cropped_dir) else []

    os.makedirs(output_dir, exist_ok=True)

    for attempt in range(MAX_ATTEMPTS):
        prompt = (
            f"The previous building image scored {score}/5. Feedback: {reason}\n"
            f"{annotation_desc}\n"
            f"Please generate an improved building facade image addressing the feedback. "
            f"Focus on fixing the issues mentioned."
        )

        ref_images = images[:1] + cropped_images[:2]
        response = client.generate_image(prompt, images=ref_images, temperature=0.8)

        if response:
            result_path = os.path.join(output_dir, f"regen_attempt_{attempt}.json")
            with open(result_path, "w", encoding="utf-8") as f:
                json.dump({
                    "attempt": attempt,
                    "previous_score": score,
                    "previous_reason": reason,
                    "response": response,
                }, f, indent=2, ensure_ascii=False)
            break


def run(obj_save_path: str, *, max_workers: int = 8, **config_overrides) -> None:
    """Run reflect-regen cycle on all buildings that scored below threshold."""
    cfg = get_config(**config_overrides)
    if not cfg.vlm_api_key:
        print("Error: VLM_API_KEY (or OPENROUTER_API_KEY) not set")
        return

    client = VLMClient(api_key=cfg.vlm_api_key, model=cfg.vlm_model)
    root = Path(obj_save_path)
    dirs = sorted(str(p) for p in root.iterdir() if p.is_dir())

    for d in tqdm(dirs, desc="Regenerating"):
        try:
            _process_building(d, client)
        except Exception as e:
            print(f"Error: {d}: {e}")
