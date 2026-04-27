"""Stage entry: build road-network mesh from a pycityproto Map .pb."""

from __future__ import annotations

import os

from urbanworld.common.blender_runner import run_blender_script
from urbanworld.config import get_config


def run(
    pb_path: str,
    output_blend: str,
    *,
    projection: str,
    ref_lat: float,
    ref_lon: float,
    texture: str | None = None,
    road_height: float = 0.2,
    texture_repeat: float = 10.0,
    crosswalk_stripe_width: float = 0.5,
    crosswalk_stripe_spacing: float = 0.5,
    crosswalk_width: float = 4.0,
    stop_line_width: float = 0.4,
    stop_line_offset: float = 3.0,
    valid_lane_type: int = 1,
    max_roads: int = 0,
    max_junctions: int = 0,
    **config_overrides,
) -> str:
    """Generate a road-network .blend from a .pb file.

    Args:
        pb_path: pycityproto Map .pb (output of ``urbanworld env osm-to-pb``).
        output_blend: output ``.blend`` path.
        projection: pyproj projection string used to interpret the .pb's
            local x/y coords. Must match the projection used by ``osm-to-pb``.
        ref_lat / ref_lon: anchor for the local-meter scene frame.
            Must match the parcel/tree CLIs to keep the layers aligned.
        texture: optional albedo PNG; falls back to procedural asphalt.
        road_height, texture_repeat, crosswalk_*, stop_line_*: see CLI help.
        max_roads / max_junctions: 0 = unlimited.
    """
    cfg = get_config(**config_overrides)

    if not os.path.exists(pb_path):
        raise FileNotFoundError(f"PB map file not found: {pb_path}")

    out_dir = os.path.dirname(os.path.abspath(output_blend))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    args = [
        "--pb", pb_path,
        "--output", output_blend,
        "--projection", projection,
        "--ref-lat", str(ref_lat),
        "--ref-lon", str(ref_lon),
        "--road-height", str(road_height),
        "--texture-repeat", str(texture_repeat),
        "--crosswalk-stripe-width", str(crosswalk_stripe_width),
        "--crosswalk-stripe-spacing", str(crosswalk_stripe_spacing),
        "--crosswalk-width", str(crosswalk_width),
        "--stop-line-width", str(stop_line_width),
        "--stop-line-offset", str(stop_line_offset),
        "--valid-lane-type", str(valid_lane_type),
        "--max-roads", str(max_roads),
        "--max-junctions", str(max_junctions),
    ]
    tex = texture or cfg.road_texture_path
    if tex:
        args += ["--texture", tex]

    run_blender_script(cfg.blender_path, "env_road_network.py", args)
    return output_blend
