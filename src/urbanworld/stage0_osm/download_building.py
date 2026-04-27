"""Stage 0: Download and divide OSM building data via Blender + blosm."""

from __future__ import annotations

import importlib.resources

from urbanworld.common.blender_runner import run_blender_script
from urbanworld.config import get_config


def run(
    bbox: tuple[float, float, float, float],
    obj_save_path: str,
    osm_save_path: str,
    *,
    export_path: str = "",
    default_level_height: float = 3.0,
    default_building_level: int = 10,
    **config_overrides,
) -> None:
    """Download OSM building data and divide into individual meshes.

    Args:
        bbox: (min_lat, min_lon, max_lat, max_lon).
        obj_save_path: Output directory for per-building OBJ files.
        osm_save_path: Directory for cached OSM data.
        export_path: Path for combined scene export.
        default_level_height: Default height per floor (meters).
        default_building_level: Default number of floors when OSM data is missing.
    """
    cfg = get_config(**config_overrides)

    # Resolve bundled data files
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
            "--export_path", export_path or f"{obj_save_path}/map_all/",
            "--default_level_height", str(default_level_height),
            "--default_building_level", str(default_building_level),
        ]

        run_blender_script(cfg.blender_path, "osm_download_building.py", args)
