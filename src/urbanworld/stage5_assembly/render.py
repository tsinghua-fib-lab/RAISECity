"""Stage 5: Render final scene objects via Blender."""

from __future__ import annotations

from urbanworld.common.blender_runner import run_blender_script
from urbanworld.config import get_config


def run(obj_save_path: str, **config_overrides) -> None:
    """Render final scene objects.

    Args:
        obj_save_path: Root directory with scene data.
    """
    cfg = get_config(**config_overrides)
    args = ["--obj_save_path", obj_save_path]
    run_blender_script(cfg.blender_path, "render_object.py", args)
