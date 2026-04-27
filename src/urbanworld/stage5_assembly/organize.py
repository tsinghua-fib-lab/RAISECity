"""Stage 5: Organize all scene elements into a combined GLTF file via Blender."""

from __future__ import annotations

from urbanworld.common.blender_runner import run_blender_script
from urbanworld.config import get_config


def run(obj_save_path: str, output_path: str, **config_overrides) -> None:
    """Assemble buildings, terrain, roads, vegetation into a combined scene.

    Args:
        obj_save_path: Root directory with building/terrain/road subdirectories.
        output_path: Output GLTF file path.
    """
    cfg = get_config(**config_overrides)
    args = ["--obj_save_path", obj_save_path, "--output_path", output_path]
    run_blender_script(cfg.blender_path, "organize_scene.py", args)
