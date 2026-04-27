"""Stage 0: Enrich building heights from GABLE dataset using spatial join.

This is the only non-Blender script in stage 0.
Height priority: OSM height > GABLE height > calculated_height.
"""

from __future__ import annotations

import csv
import json
import os
import re
import shutil
import warnings

import numpy as np
import pandas as pd
from tqdm import tqdm

warnings.filterwarnings("ignore")

IOU_THRESHOLD = 0.3
BBOX_BUFFER = 0.005
CALC_CRS = "EPSG:3857"


def load_gable_data(gable_path: str, filtered_path: str | None, bbox: tuple):
    """Load GABLE building-height GeoJSON, with optional bbox-filtered cache."""
    import geopandas as gpd

    if filtered_path and os.path.exists(filtered_path):
        gdf = gpd.read_file(filtered_path)
    else:
        gdf = None
        try:
            gdf = gpd.read_file(gable_path, bbox=bbox, engine="pyogrio")
        except Exception:
            pass
        if gdf is None:
            try:
                gdf = gpd.read_file(gable_path, bbox=bbox)
            except Exception:
                pass
        if gdf is None:
            gdf = gpd.read_file(gable_path)
            gdf = gdf.cx[bbox[0] : bbox[2], bbox[1] : bbox[3]]
        if filtered_path and not gdf.empty:
            os.makedirs(os.path.dirname(filtered_path), exist_ok=True)
            gdf.to_file(filtered_path, driver="GeoJSON")

    if gdf.empty:
        return gdf

    if "height" in gdf.columns:
        gdf["height"] = pd.to_numeric(gdf["height"], errors="coerce")
    else:
        gdf["height"] = np.nan

    gdf = gdf[gdf.geometry.is_valid].reset_index(drop=True)
    return gdf


def match_buildings(osm_gdf, gable_gdf):
    """Vectorized building matching via IoU + centroid fallback."""
    import geopandas as gpd

    osm_proj = osm_gdf[["_idx", "geometry"]].to_crs(CALC_CRS)

    gable_valid = gable_gdf[gable_gdf["height"].notna()].copy()
    if gable_valid.empty:
        return pd.DataFrame()

    gable_proj = gable_valid[["height", "geometry"]].to_crs(CALC_CRS)
    gable_proj["_gidx"] = np.arange(len(gable_proj))

    joined = gpd.sjoin(osm_proj, gable_proj[["_gidx", "height", "geometry"]], how="inner", predicate="intersects")

    iou_matches = pd.DataFrame()
    if not joined.empty:
        gable_geoms = gable_proj.geometry.iloc[joined["index_right"].values].values
        osm_geoms = joined.geometry.values
        inter = gpd.GeoSeries(osm_geoms, crs=CALC_CRS).intersection(gpd.GeoSeries(gable_geoms, crs=CALC_CRS)).area
        area_osm = gpd.GeoSeries(osm_geoms, crs=CALC_CRS).area
        area_gable = gpd.GeoSeries(gable_geoms, crs=CALC_CRS).area
        union = area_osm + area_gable - inter
        joined["iou"] = np.where(union > 0, inter / union, 0.0)
        valid = joined[joined["iou"] >= IOU_THRESHOLD]
        if not valid.empty:
            best_idx = valid.groupby("_idx")["iou"].idxmax()
            iou_matches = valid.loc[best_idx, ["_idx", "height"]].copy()
            iou_matches["match_method"] = "iou"

    matched_ids = set(iou_matches["_idx"]) if not iou_matches.empty else set()
    remain = osm_proj[~osm_proj["_idx"].isin(matched_ids)].copy()

    centroid_matches = pd.DataFrame()
    if not remain.empty:
        remain["geometry"] = remain.geometry.centroid
        cj = gpd.sjoin(remain[["_idx", "geometry"]], gable_proj[["height", "geometry"]], how="inner", predicate="within")
        if not cj.empty:
            cj = cj.drop_duplicates(subset=["_idx"])
            centroid_matches = cj[["_idx", "height"]].copy()
            centroid_matches["match_method"] = "centroid"

    return pd.concat([iou_matches, centroid_matches], ignore_index=True)


def _build_name_to_dir_mapping(data_dir: str) -> dict[str, str]:
    mapping = {}
    for item in os.listdir(data_dir):
        item_path = os.path.join(data_dir, item)
        if os.path.isdir(item_path) and "buildings" in item:
            match = re.search(r"(\d+)$", item)
            if match:
                num = match.group(1)
                building_name = f"buildings.{num.zfill(3)}"
                mapping[building_name] = item_path
    return mapping


def _scale_obj_file(src_path: str, dst_path: str, old_height: float, new_height: float) -> bool:
    if old_height <= 0 or new_height <= 0:
        shutil.copy(src_path, dst_path)
        return False
    scale_factor = new_height / old_height
    with open(src_path, "r", encoding="utf-8") as f:
        lines = f.readlines()
    updated = []
    for line in lines:
        if line.startswith("v "):
            parts = line.split()
            if len(parts) >= 4:
                x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
                y *= scale_factor
                updated.append(f"v {x} {y} {z}\n")
            else:
                updated.append(line)
        else:
            updated.append(line)
    with open(dst_path, "w", encoding="utf-8") as f:
        f.writelines(updated)
    return True


def run(obj_save_path: str, gable_geojson_path: str) -> None:
    """Main entry point: enrich building heights from GABLE dataset."""
    import geopandas as gpd

    osm_file = os.path.join(obj_save_path, "buildings.geojson")
    filtered_gable_file = os.path.join(obj_save_path, "filtered_gable_buildings.geojson")
    output_geojson = os.path.join(obj_save_path, "updated_buildings.geojson")
    output_csv = os.path.join(obj_save_path, "updated_buildings_metadata.csv")

    osm_gdf = gpd.read_file(osm_file)
    if osm_gdf.empty:
        print("OSM data is empty")
        return

    total_osm = len(osm_gdf)
    osm_gdf["_idx"] = np.arange(total_osm)
    name_to_dir = _build_name_to_dir_mapping(obj_save_path)

    bounds = osm_gdf.total_bounds
    bbox = (bounds[0] - BBOX_BUFFER, bounds[1] - BBOX_BUFFER, bounds[2] + BBOX_BUFFER, bounds[3] + BBOX_BUFFER)

    gable_gdf = load_gable_data(gable_geojson_path, filtered_gable_file, bbox)
    if gable_gdf.empty:
        print("No GABLE data found")
        return

    all_matches = match_buildings(osm_gdf, gable_gdf)

    if not all_matches.empty:
        all_matches = all_matches.rename(columns={"height": "gable_height"})
        osm_gdf = osm_gdf.merge(all_matches[["_idx", "gable_height", "match_method"]], on="_idx", how="left")
    else:
        osm_gdf["gable_height"] = None
        osm_gdf["match_method"] = None

    osm_gdf["gable_matched"] = osm_gdf["gable_height"].notna()
    gable_heights = dict(zip(osm_gdf["building_name"].fillna(""), osm_gdf["gable_height"]))

    update_stats = {"updated": 0, "copied": 0, "failed": 0}
    for building_name, building_dir in tqdm(name_to_dir.items(), desc="Updating files"):
        meta_src = os.path.join(building_dir, "meta_info.json")
        if not os.path.exists(meta_src):
            update_stats["failed"] += 1
            continue
        try:
            with open(meta_src, "r", encoding="utf-8") as f:
                meta = json.load(f)

            osm_height = meta.get("height")
            calculated_height = meta.get("calculated_height")
            gable_height = gable_heights.get(building_name)

            updated_dir = os.path.join(building_dir, "updated_data")
            os.makedirs(updated_dir, exist_ok=True)

            meta["gable_height"] = float(gable_height) if gable_height is not None and not pd.isna(gable_height) else None

            with open(os.path.join(updated_dir, "meta_info.json"), "w", encoding="utf-8") as f:
                json.dump(meta, f, indent=4, ensure_ascii=False)

            obj_src = os.path.join(building_dir, "mesh.obj")
            obj_dst = os.path.join(updated_dir, "mesh.obj")
            if not os.path.exists(obj_src):
                update_stats["failed"] += 1
                continue

            if osm_height is not None and osm_height > 0:
                shutil.copy(obj_src, obj_dst)
                update_stats["copied"] += 1
            elif gable_height is not None and not pd.isna(gable_height) and calculated_height and calculated_height > 0:
                _scale_obj_file(obj_src, obj_dst, calculated_height, gable_height)
                update_stats["updated"] += 1
            else:
                shutil.copy(obj_src, obj_dst)
                update_stats["copied"] += 1
        except Exception:
            update_stats["failed"] += 1

    osm_gdf = osm_gdf.drop(columns=["_idx"], errors="ignore")
    osm_gdf.to_file(output_geojson, driver="GeoJSON")

    csv_src = os.path.join(obj_save_path, "building_metadata.csv")
    if os.path.exists(csv_src):
        with open(csv_src, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            fieldnames = list(reader.fieldnames)
            if "gable_height" not in fieldnames:
                fieldnames.append("gable_height")
            rows = list(reader)
        for row in rows:
            name = row.get("building_name")
            gh = gable_heights.get(name)
            row["gable_height"] = str(gh) if pd.notna(gh) else ""
        with open(output_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    matched_count = int(osm_gdf["gable_matched"].sum())
    print(f"Done: {matched_count}/{total_osm} buildings matched. "
          f"Files: {update_stats['updated']} scaled, {update_stats['copied']} copied, {update_stats['failed']} failed.")
