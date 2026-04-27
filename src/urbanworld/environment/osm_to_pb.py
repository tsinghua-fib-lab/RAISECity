"""Build a pycityproto Map .pb from an OSM bbox via mosstool.

The pipeline entry-point ``urbanworld env osm-to-pb`` calls this. The
resulting .pb is consumed by ``urbanworld env roads`` (read by
``PBMapSource``) to generate the road-network mesh.

Requires the ``env-road`` extra (mosstool + pycityproto + pyproj +
shapely + protobuf)::

    uv sync --extra env-road
"""

from __future__ import annotations

import os
from typing import Tuple

BboxT = Tuple[float, float, float, float]  # (min_lat, min_lon, max_lat, max_lon)


def _build_local_tmerc(
    bbox: BboxT,
    ref_lat: float | None,
    ref_lon: float | None,
) -> str:
    """Construct a local transverse-Mercator proj string at the bbox center
    (or the provided reference point if given)."""
    min_lat, min_lon, max_lat, max_lon = bbox
    lat0 = ref_lat if ref_lat is not None else (min_lat + max_lat) / 2
    lon0 = ref_lon if ref_lon is not None else (min_lon + max_lon) / 2
    return f"+proj=tmerc +lat_0={lat0} +lon_0={lon0}"


def run(
    bbox: BboxT,
    output_pb: str,
    *,
    projection: str | None = None,
    ref_lat: float | None = None,
    ref_lon: float | None = None,
    name: str = "urbanworld_map",
    osm_cache_path: str | None = None,
    geojson_cache_path: str | None = None,
    enable_tqdm: bool = True,
) -> str:
    """Download OSM data for ``bbox`` and write a pycityproto Map ``.pb``.

    Args:
        bbox: ``(min_lat, min_lon, max_lat, max_lon)`` (matches stage0_osm).
        output_pb: where to write the serialized Map.
        projection: optional pyproj string. If omitted, a local tmerc is
            built at ``ref_lat``/``ref_lon`` (or the bbox center).
        ref_lat / ref_lon: anchor for the auto-projection; ignored when
            ``projection`` is given.
        name: city name embedded in the resulting Map.
        osm_cache_path: optional path; if set, the geojson topology
            produced by ``RoadNet.create_road_net`` is also written there.
            (Useful if you want to re-run Builder without re-downloading
            from Overpass.)
        geojson_cache_path: alias of ``osm_cache_path`` for clarity.
        enable_tqdm: pass through to ``Builder`` for progress bars.

    Returns:
        ``output_pb`` (also writes a ``<output_pb>.proj.txt`` sibling
        recording the projection used, so the downstream ``roads`` command
        can pick it up).
    """
    try:
        from mosstool.map.osm import RoadNet
        from mosstool.map.builder import Builder
    except ImportError as e:
        raise ImportError(
            "mosstool not installed. Install with: pip install 'urbanworld[env-road]'"
        ) from e

    min_lat, min_lon, max_lat, max_lon = bbox
    proj = projection or _build_local_tmerc(bbox, ref_lat, ref_lon)
    print(f"[osm-to-pb] bbox={bbox} proj={proj!r}")

    print("[osm-to-pb] (1/3) downloading + processing OSM road net...")
    rn = RoadNet(
        proj_str=proj,
        min_latitude=min_lat,
        min_longitude=min_lon,
        max_latitude=max_lat,
        max_longitude=max_lon,
    )
    topo_path = osm_cache_path or geojson_cache_path
    if topo_path:
        os.makedirs(os.path.dirname(topo_path) or ".", exist_ok=True)
    topo = rn.create_road_net(output_path=topo_path)

    print("[osm-to-pb] (2/3) building Map proto via mosstool.Builder...")
    builder = Builder(net=topo, proj_str=proj, enable_tqdm=enable_tqdm)
    map_pb = builder.build(name)

    print(f"[osm-to-pb] (3/3) writing {output_pb}...")
    out_dir = os.path.dirname(output_pb)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(output_pb, "wb") as f:
        f.write(map_pb.SerializeToString())

    proj_sidecar = output_pb + ".proj.txt"
    with open(proj_sidecar, "w", encoding="utf-8") as f:
        f.write(proj + "\n")

    size_mb = os.path.getsize(output_pb) / 1024 / 1024
    print(
        f"[osm-to-pb] done. {output_pb} ({size_mb:.2f} MB) "
        f"+ projection saved to {proj_sidecar}"
    )
    return output_pb
