"""Stage 0: Download and divide OSM non-building elements (roads, vegetation, water, etc.)."""

from __future__ import annotations

import importlib.resources

from urbanworld.common.blender_runner import run_blender_script
from urbanworld.config import get_config


def run(
    bbox: tuple[float, float, float, float],
    obj_save_path: str,
    osm_save_path: str,
    **config_overrides,
) -> None:
    """Download OSM non-building elements (roads, vegetation, water, forest, area).

    Args:
        bbox: (min_lat, min_lon, max_lat, max_lon).
        obj_save_path: Output directory.
        osm_save_path: OSM cache directory.
    """
    cfg = get_config(**config_overrides)

    mtl_ref = importlib.resources.files("urbanworld.data") / "initial.mtl"
    png_ref = importlib.resources.files("urbanworld.data") / "initial_material.png"

    with importlib.resources.as_file(mtl_ref) as mtl_path, importlib.resources.as_file(png_ref) as png_path:
        args = [
            "--min_lat", str(bbox[0]),
            "--min_lon", str(bbox[1]),
            "--max_lat", str(bbox[2]),
            "--max_lon", str(bbox[3]),
            "--obj_save_path", obj_save_path,
            "--osm_save_path", osm_save_path,
            "--mtl_file", str(mtl_path),
            "--png_file", str(png_path),
            "--addonpath", cfg.blosm_addon_path,
            "--asset_save_path", cfg.blosm_assets_path,
        ]

        run_blender_script(cfg.blender_path, "osm_download_others.py", args)
