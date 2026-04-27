"""Stage 4: 3D mesh generation using Hunyuan3D (optional dependency).

Unified version replacing the 16 partition scripts (new_mesh_gen_p1-p8, paint_mesh_gen_p1-p8).
Use ``--partition`` and ``--total-partitions`` to split work across processes.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from tqdm import tqdm

from urbanworld.common.image import list_image_files
from urbanworld.common.parallel import iter_building_dirs
from urbanworld.config import get_config


def _setup_hunyuan(cfg) -> bool:
    """Add Hunyuan3D to sys.path. Returns True if available."""
    hy_path = cfg.hunyuan3d_path
    if not hy_path or not os.path.isdir(hy_path):
        return False

    for subdir in ("hy3dshape", "hy3dpaint", ""):
        p = os.path.join(hy_path, subdir)
        if p not in sys.path:
            sys.path.insert(0, p)

    if cfg.hf_home:
        os.environ["HF_HOME"] = cfg.hf_home

    return True


def _get_gen_images_dir(dir_path: str) -> str | None:
    """Find the best available generated images directory."""
    candidates = [
        "gen_images_regen_assessed",
        "gen_images_regen",
        "building_imagine_images",
        "gen_images_plus",
    ]
    for name in candidates:
        p = os.path.join(dir_path, name)
        if os.path.isdir(p) and os.listdir(p):
            return p
    return None


def run(
    obj_save_path: str,
    *,
    partition: int | None = None,
    total_partitions: int | None = None,
    **config_overrides,
) -> None:
    """Generate textured 3D meshes from imagined building images.

    Args:
        obj_save_path: Root directory containing building subdirectories.
        partition: 0-indexed partition to process (for parallel execution).
        total_partitions: Total number of partitions.
    """
    cfg = get_config(**config_overrides)

    if not _setup_hunyuan(cfg):
        print(f"Error: Hunyuan3D not found at HUNYUAN3D_PATH='{cfg.hunyuan3d_path}'")
        print("Install Hunyuan3D or set HUNYUAN3D_PATH environment variable.")
        return

    from PIL import Image

    try:
        from hy3dshape.rembg import BackgroundRemover
        from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline
        from textureGenPipeline import Hunyuan3DPaintPipeline, Hunyuan3DPaintConfig
    except ImportError as e:
        print(f"Error: Cannot import Hunyuan3D modules: {e}")
        print("Ensure Hunyuan3D is properly installed and HUNYUAN3D_PATH is set.")
        return

    # Initialize pipelines
    model_path = cfg.hunyuan3d_model_path or cfg.hunyuan3d_path
    pipeline_shapegen = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(model_path)

    max_num_view = 6
    resolution = 512
    conf = Hunyuan3DPaintConfig(max_num_view, resolution)

    # Set checkpoint paths relative to HUNYUAN3D_PATH
    hy_path = cfg.hunyuan3d_path
    conf.realesrgan_ckpt_path = os.path.join(hy_path, "hy3dpaint/ckpt/RealESRGAN_x4plus.pth")
    conf.multiview_cfg_path = os.path.join(hy_path, "hy3dpaint/cfgs/hunyuan-paint-pbr.yaml")
    conf.custom_pipeline = os.path.join(hy_path, "hy3dpaint/hunyuanpaintpbr")

    paint_pipeline = Hunyuan3DPaintPipeline(conf)
    rembg = BackgroundRemover()

    # Collect building directories
    all_dirs = sorted(
        d for d in iter_building_dirs(obj_save_path)
        if _get_gen_images_dir(d) is not None
    )

    # Apply partitioning
    if partition is not None and total_partitions is not None:
        chunk_size = max(1, len(all_dirs) // total_partitions)
        start = partition * chunk_size
        end = start + chunk_size if partition < total_partitions - 1 else len(all_dirs)
        all_dirs = all_dirs[start:end]

    for dir_path in tqdm(all_dirs, desc="Generating meshes"):
        dir_name = os.path.basename(dir_path)
        gen_images_dir = _get_gen_images_dir(dir_path)
        output_dir = os.path.join(dir_path, "gen_mesh_plus")

        if os.path.isdir(output_dir) and os.listdir(output_dir):
            continue

        os.makedirs(output_dir, exist_ok=True)

        target_file = os.path.join(output_dir, f"{dir_name}_textured.glb")
        if os.path.exists(target_file):
            continue

        images = list_image_files(gen_images_dir)
        if not images:
            continue

        try:
            input_image = Image.open(images[0]).convert("RGB")
            input_image = rembg(input_image)

            mesh = pipeline_shapegen(image=input_image, num_inference_steps=30)

            textured_mesh = paint_pipeline(mesh, image=input_image)
            textured_mesh.export(target_file)
            print(f"Generated: {target_file}")
        except Exception as e:
            print(f"Error generating mesh for {dir_name}: {e}")
