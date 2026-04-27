"""Stage 2: Preprocess street view images for inpainting via VLM."""

from __future__ import annotations

import json
import os
from pathlib import Path

from tqdm import tqdm

from urbanworld.common.vlm import VLMClient
from urbanworld.config import get_config


def _process_building(dir_path: str, client: VLMClient) -> None:
    pano_dir = os.path.join(dir_path, "baidu_street_view", "baidu_street_view")
    preprocessed_dir = os.path.join(dir_path, "preprocessed_pano_images")

    if not os.path.isdir(pano_dir) or not os.listdir(pano_dir):
        return

    if os.path.isdir(preprocessed_dir) and os.listdir(preprocessed_dir):
        return

    os.makedirs(preprocessed_dir, exist_ok=True)

    for fname in sorted(os.listdir(pano_dir)):
        if not fname.lower().endswith(".png"):
            continue

        img_path = os.path.join(pano_dir, fname)
        output_path = os.path.join(preprocessed_dir, fname)

        if os.path.exists(output_path):
            continue

        prompt = (
            "This is a panoramic street view image. "
            "Please identify the main building in this image and describe what areas "
            "would need inpainting to remove obstructions (trees, vehicles, signs) "
            "that block the building facade. "
            "Respond in JSON with 'has_obstructions' (boolean) and 'description' (string)."
        )
        result = client.infer(prompt, images=[img_path], temperature=0.3)

        result_path = output_path.replace(".png", "_analysis.json")
        if result:
            with open(result_path, "w", encoding="utf-8") as f:
                json.dump(result, f, indent=2, ensure_ascii=False)


def run(obj_save_path: str, *, max_workers: int = 8, **config_overrides) -> None:
    """Run inpainting preprocessing on all buildings."""
    cfg = get_config(**config_overrides)
    if not cfg.vlm_api_key:
        print("Error: VLM_API_KEY (or OPENROUTER_API_KEY) not set")
        return

    client = VLMClient(api_key=cfg.vlm_api_key, model=cfg.vlm_model)
    root = Path(obj_save_path)
    dirs = sorted(str(p) for p in root.iterdir() if p.is_dir())

    for d in tqdm(dirs, desc="Preprocessing"):
        _process_building(d, client)
