"""Stage entry: build land-parcel mesh from a filtered GeoPackage."""

from __future__ import annotations

import os

from urbanworld.common.blender_runner import run_blender_script
from urbanworld.config import get_config


def run(
    input_gpkg: str,
    output_blend: str,
    *,
    ref_lat: float,
    ref_lon: float,
    parcel_height: float = 0.1,
    texture_repeat: float = 50.0,
    max_parcels_per_class: int = 0,
    **config_overrides,
) -> str:
    """Generate a land-parcel .blend from a filtered ``.gpkg``."""
    cfg = get_config(**config_overrides)

    if not os.path.exists(input_gpkg):
        raise FileNotFoundError(f"input gpkg not found: {input_gpkg}")

    out_dir = os.path.dirname(os.path.abspath(output_blend))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    args = [
        "--input", input_gpkg,
        "--output", output_blend,
        "--ref-lat", str(ref_lat),
        "--ref-lon", str(ref_lon),
        "--parcel-height", str(parcel_height),
        "--texture-repeat", str(texture_repeat),
        "--max-parcels-per-class", str(max_parcels_per_class),
    ]

    run_blender_script(cfg.blender_path, "env_parcel_mesh.py", args)
    return output_blend
