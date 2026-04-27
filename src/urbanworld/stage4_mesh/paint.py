"""Stage 4: Paint textures onto existing building meshes using Hunyuan3D."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from tqdm import tqdm

from urbanworld.common.image import list_image_files
from urbanworld.common.parallel import iter_building_dirs
from urbanworld.config import get_config


def run(
    obj_save_path: str,
    *,
    partition: int | None = None,
    total_partitions: int | None = None,
    **config_overrides,
) -> None:
    """Paint PBR textures on existing OBJ meshes using Hunyuan3D."""
    cfg = get_config(**config_overrides)

    hy_path = cfg.hunyuan3d_path
    if not hy_path or not os.path.isdir(hy_path):
        print(f"Error: Hunyuan3D not found at '{hy_path}'")
        return

    for subdir in ("hy3dshape", "hy3dpaint", ""):
        p = os.path.join(hy_path, subdir)
        if p not in sys.path:
            sys.path.insert(0, p)
    if cfg.hf_home:
        os.environ["HF_HOME"] = cfg.hf_home

    try:
        import trimesh
        from PIL import Image
        from hy3dshape.rembg import BackgroundRemover
        from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline
        from textureGenPipeline import Hunyuan3DPaintPipeline, Hunyuan3DPaintConfig
    except ImportError as e:
        print(f"Error: Cannot import required modules: {e}")
        return

    model_path = cfg.hunyuan3d_model_path or hy_path
    pipeline_shapegen = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(model_path)

    max_num_view = 6
    resolution = 512
    conf = Hunyuan3DPaintConfig(max_num_view, resolution)
    conf.realesrgan_ckpt_path = os.path.join(hy_path, "hy3dpaint/ckpt/RealESRGAN_x4plus.pth")
    conf.multiview_cfg_path = os.path.join(hy_path, "hy3dpaint/cfgs/hunyuan-paint-pbr.yaml")
    conf.custom_pipeline = os.path.join(hy_path, "hy3dpaint/hunyuanpaintpbr")

    paint_pipeline = Hunyuan3DPaintPipeline(conf)
    rembg = BackgroundRemover()

    all_dirs = sorted(iter_building_dirs(obj_save_path))

    # Apply partitioning
    if partition is not None and total_partitions is not None:
        chunk_size = max(1, len(all_dirs) // total_partitions)
        start = partition * chunk_size
        end = start + chunk_size if partition < total_partitions - 1 else len(all_dirs)
        all_dirs = all_dirs[start:end]

    for dir_path in tqdm(all_dirs, desc="Painting meshes"):
        dir_name = os.path.basename(dir_path)
        obj_path = os.path.join(dir_path, "mesh.obj")
        updated_obj = os.path.join(dir_path, "updated_data", "mesh.obj")
        if os.path.exists(updated_obj):
            obj_path = updated_obj

        if not os.path.exists(obj_path):
            continue

        # Find reference image
        gen_dir = None
        for candidate in ("building_imagine_images", "gen_images_regen", "gen_images_plus"):
            p = os.path.join(dir_path, candidate)
            if os.path.isdir(p) and os.listdir(p):
                gen_dir = p
                break
        if gen_dir is None:
            continue

        output_dir = os.path.join(dir_path, "gen_mesh_plus")
        target_file = os.path.join(output_dir, f"{dir_name}_textured.glb")
        if os.path.exists(target_file):
            continue

        os.makedirs(output_dir, exist_ok=True)

        images = list_image_files(gen_dir)
        if not images:
            continue

        try:
            mesh = trimesh.load(obj_path, force="mesh")
            if isinstance(mesh, trimesh.Scene):
                mesh = mesh.dump(concatenate=True)

            input_image = Image.open(images[0]).convert("RGB")
            input_image = rembg(input_image)

            textured_mesh = paint_pipeline(mesh, image=input_image)
            textured_mesh.export(target_file)
            print(f"Painted: {target_file}")
        except Exception as e:
            print(f"Error painting {dir_name}: {e}")
