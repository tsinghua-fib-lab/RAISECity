"""Stage 5: Replace placeholder building meshes with generated textured meshes."""

from __future__ import annotations

from urbanworld.common.blender_runner import run_blender_script
from urbanworld.config import get_config


def run(obj_save_path: str, output_path: str, **config_overrides) -> None:
    """Replace OSM placeholder meshes with Hunyuan3D-generated textured meshes.

    Args:
        obj_save_path: Root directory with building subdirectories.
        output_path: Output GLTF file path.
    """
    cfg = get_config(**config_overrides)
    args = ["--obj_save_path", obj_save_path, "--output_path", output_path]
    run_blender_script(cfg.blender_path, "replace_mesh.py", args)
