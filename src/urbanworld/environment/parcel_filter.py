"""Land parcel pre-filter.

Filter a country-wide EULUC (or similar) GeoPackage to a target bbox so
that downstream parcel-mesh generation only has to chew through a tiny
subset of the data. Pure Python, no Blender.

Ported from VirtualCity/LandParcel/filter_gpkg_by_bounds.py.

Requires the ``env-parcel`` extra::

    uv sync --extra env-parcel
"""

from __future__ import annotations

import os
import time
from typing import Tuple

BoundsT = Tuple[float, float, float, float]  # (min_lon, min_lat, max_lon, max_lat)


def parse_bounds(bounds_str: str) -> BoundsT:
    """Parse a ``min_lon,min_lat,max_lon,max_lat`` string."""
    parts = [float(x.strip()) for x in bounds_str.split(",")]
    if len(parts) != 4:
        raise ValueError("bounds must have 4 values: min_lon,min_lat,max_lon,max_lat")

    min_lon, min_lat, max_lon, max_lat = parts
    if min_lon >= max_lon:
        raise ValueError(f"min_lon ({min_lon}) must be < max_lon ({max_lon})")
    if min_lat >= max_lat:
        raise ValueError(f"min_lat ({min_lat}) must be < max_lat ({max_lat})")
    if not (-180 <= min_lon <= 180 and -180 <= max_lon <= 180):
        raise ValueError("longitude must be in [-180, 180]")
    if not (-90 <= min_lat <= 90 and -90 <= max_lat <= 90):
        raise ValueError("latitude must be in [-90, 90]")
    return min_lon, min_lat, max_lon, max_lat


def run(input_path: str, output_path: str, bounds: BoundsT) -> dict:
    """Filter ``input_path`` (gpkg) to ``bounds`` and write ``output_path``.

    Returns a dict with statistics (input_count, output_count,
    class_distribution, timings).
    """
    try:
        import geopandas as gpd
        from shapely.geometry import box
    except ImportError as e:
        raise ImportError(
            "geopandas/shapely not installed. Install with: pip install 'urbanworld[env-parcel]'"
        ) from e

    if not os.path.exists(input_path):
        raise FileNotFoundError(f"input file not found: {input_path}")

    min_lon, min_lat, max_lon, max_lat = bounds

    print("=" * 60)
    print(f"GeoPackage filter: {input_path}")
    print(f"bounds: lon [{min_lon}, {max_lon}], lat [{min_lat}, {max_lat}]")
    print("-" * 60)

    print("[1/4] reading GeoPackage with bbox prefilter...")
    t0 = time.time()
    bbox = (min_lon, min_lat, max_lon, max_lat)
    gdf = gpd.read_file(input_path, bbox=bbox)
    read_time = time.time() - t0
    print(f"      read in {read_time:.2f}s, {len(gdf)} rows after bbox prefilter")

    if len(gdf) == 0:
        print("[warn] no records in the requested bounds")
        return {
            "input_count": 0,
            "output_count": 0,
            "class_distribution": {},
            "bounds": bounds,
            "read_time": read_time,
            "filter_time": 0.0,
            "save_time": 0.0,
        }

    print("[2/4] precise intersect filter...")
    t0 = time.time()
    bbox_polygon = box(min_lon, min_lat, max_lon, max_lat)
    mask = gdf.geometry.intersects(bbox_polygon)
    gdf_filtered = gdf[mask].copy()
    filter_time = time.time() - t0
    print(f"      filtered in {filter_time:.2f}s, {len(gdf_filtered)} rows remain")

    print("[3/4] class distribution...")
    class_distribution: dict = {}
    if "Class" in gdf_filtered.columns:
        class_distribution = (
            gdf_filtered["Class"].value_counts().sort_index().to_dict()
        )
        for cls, count in sorted(class_distribution.items()):
            print(f"        Class {cls}: {count:,}")

    print(f"[4/4] writing {output_path}...")
    t0 = time.time()
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    gdf_filtered.to_file(output_path, driver="GPKG")
    save_time = time.time() - t0
    print(f"      saved in {save_time:.2f}s")
    print("-" * 60)
    print(
        f"done. {len(gdf_filtered):,} parcels, "
        f"{len(class_distribution)} classes, "
        f"{os.path.getsize(output_path) / 1024 / 1024:.2f} MB"
    )

    return {
        "input_count": len(gdf),
        "output_count": len(gdf_filtered),
        "class_distribution": class_distribution,
        "bounds": bounds,
        "read_time": read_time,
        "filter_time": filter_time,
        "save_time": save_time,
    }
