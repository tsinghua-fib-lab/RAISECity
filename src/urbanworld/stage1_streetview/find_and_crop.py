"""Stage 1: Find and crop buildings from street view images using OWL-ViT."""

from __future__ import annotations

import os
from typing import Optional

from tqdm import tqdm

from urbanworld.common.parallel import iter_building_dirs
from urbanworld.config import get_config

CONFIDENCE_THRESHOLD = 0.01
DEFAULT_BATCH_SIZE = 16


def _batch_inference(image_paths: list[str], processor, model, device) -> list[dict]:
    """Run OWL-ViT batch inference on multiple images."""
    import torch
    from PIL import Image

    images = []
    valid_paths = []
    for path in image_paths:
        if os.path.exists(path):
            try:
                img = Image.open(path).convert("RGB")
                images.append(img)
                valid_paths.append(path)
            except Exception:
                pass

    if not images:
        return []

    text_queries = ["a building"]
    texts = [text_queries for _ in images]
    inputs = processor(text=texts, images=images, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model(**inputs)

    target_sizes = torch.tensor([img.size[::-1] for img in images])
    results = processor.post_process_object_detection(
        outputs=outputs, target_sizes=target_sizes, threshold=CONFIDENCE_THRESHOLD
    )

    batch_results = []
    for path, img, result in zip(valid_paths, images, results):
        batch_results.append({
            "path": path,
            "image": img,
            "boxes": result["boxes"],
            "scores": result["scores"],
            "labels": result["labels"],
        })
    return batch_results


def _save_cropped_building(result: dict, output_path: str) -> None:
    """Save the highest-confidence cropped building image."""
    import os

    image = result["image"]
    boxes = result["boxes"]
    scores = result["scores"]

    if len(boxes) == 0:
        return

    max_idx = scores.argmax().item()
    highest_conf = scores[max_idx].item()
    box = boxes[max_idx].tolist()

    crop_box = tuple(map(int, box))
    cropped = image.crop(crop_box)

    base, ext = os.path.splitext(output_path)
    output_path = f"{base}_conf{highest_conf:.3f}{ext}"
    cropped.save(output_path)


def run(
    obj_save_path: str,
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
    model_path: Optional[str] = None,
    **config_overrides,
) -> None:
    """Run building detection and cropping on all street view images."""
    import torch
    from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

    cfg = get_config(**config_overrides)
    model_path = model_path or cfg.owlvit_model_path
    if not model_path or not os.path.isdir(model_path):
        print(f"Error: OWL-ViT model not found at '{model_path}'")
        return

    processor = AutoProcessor.from_pretrained(model_path)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(model_path)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()

    # Collect all tasks
    all_tasks = []
    for dir_path in iter_building_dirs(obj_save_path):
        pano_dir = os.path.join(dir_path, "baidu_street_view", "baidu_street_view")
        preprocessed_dir = os.path.join(dir_path, "preprocessed_pano_images")
        if os.path.isdir(preprocessed_dir) and os.listdir(preprocessed_dir):
            pano_dir = preprocessed_dir

        output_dir = os.path.join(dir_path, "cropped_building")
        if not os.path.isdir(pano_dir) or not os.listdir(pano_dir):
            continue
        if os.path.isdir(output_dir) and len(os.listdir(output_dir)) == len(os.listdir(pano_dir)):
            continue

        os.makedirs(output_dir, exist_ok=True)
        for img_name in os.listdir(pano_dir):
            if img_name.endswith(".png"):
                input_path = os.path.join(pano_dir, img_name)
                output_path = os.path.join(output_dir, img_name.replace(".png", "_cut.png"))
                all_tasks.append((input_path, output_path))

    # Batch process
    total_batches = (len(all_tasks) + batch_size - 1) // batch_size
    for i in tqdm(range(0, len(all_tasks), batch_size), total=total_batches, desc="Detecting buildings"):
        batch_tasks = all_tasks[i : i + batch_size]
        batch_paths = [t[0] for t in batch_tasks]
        batch_results = _batch_inference(batch_paths, processor, model, device)
        for result, (_, output_path) in zip(batch_results, batch_tasks):
            _save_cropped_building(result, output_path)
