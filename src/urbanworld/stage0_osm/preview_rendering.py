"""Stage 0: Render LOD1 3D previews of each building mesh via Blender."""

from __future__ import annotations

from urbanworld.common.blender_runner import run_blender_script
from urbanworld.config import get_config


def run(obj_save_path: str, **config_overrides) -> None:
    """Render preview images (diagonal/top views) for each building.

    Args:
        obj_save_path: Root directory containing building subdirectories.
    """
    cfg = get_config(**config_overrides)
    args = ["--obj_save_path", obj_save_path]
    run_blender_script(cfg.blender_path, "preview_rendering.py", args)
