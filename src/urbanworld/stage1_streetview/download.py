"""Stage 1: Download Baidu street view panoramas for each building."""

from __future__ import annotations

import json
import os
import time
from concurrent import futures
from typing import Optional
from urllib.request import urlopen

from tqdm import tqdm

from urbanworld.common.geo import wgs84_to_bd09ll
from urbanworld.common.io import load_meta_info


class _Point:
    def __init__(self, id: int, lng: float, lat: float, sid: str | None = None):
        self.id = id
        self.lng = lng
        self.lat = lat
        self.sid = sid

    def to_dict(self):
        return {"id": self.id, "lng": self.lng, "lat": self.lat, "sid": self.sid}


def _bd09_to_bd09mc(lng: float, lat: float, api_key: str) -> tuple[float, float]:
    """Convert BD-09 to BD-09MC via Baidu API."""
    max_retries = 3
    for attempt in range(max_retries):
        try:
            url = (
                f"http://api.map.baidu.com/geoconv/v1/?coords={lng},{lat}"
                f"&from=5&to=6&ak={api_key}"
            )
            conn = urlopen(url, timeout=30)
            out = conn.read()
            conn.close()
            out_json = json.loads(out)
            if out_json["status"] == 0:
                return out_json["result"][0]["x"], out_json["result"][0]["y"]
            elif out_json["status"] == 401:
                time.sleep(3 * (2**attempt))
                continue
            else:
                raise Exception(f"API error: status={out_json.get('status')}")
        except Exception:
            if attempt >= max_retries - 1:
                raise
            time.sleep(5 * (attempt + 1))
    raise Exception("bd09_to_bd09mc failed after max retries")


def _loc_to_sid(node_id: int, lng: float, lat: float):
    """Query Baidu for street view SID at a location."""
    try:
        url = (
            f"https://mapsv0.bdimg.com/?udt=20200902&qt=qsdata&x={lng}&y={lat}"
            "&l=17.031000000000002&action=0&mode=day&t=1530956939770"
        )
        conn = urlopen(url, timeout=30)
        out = conn.read()
        conn.close()
    except Exception:
        try:
            time.sleep(5)
            conn = urlopen(url, timeout=30)
            out = conn.read()
            conn.close()
        except Exception:
            return node_id, -2, -2, -2

    out_json = json.loads(out)
    if "content" in out_json:
        return node_id, out_json["content"]["id"], out_json["content"]["x"], out_json["content"]["y"]
    return node_id, -1, -1, -1


def _download_image_worker(key: str, info: dict, output_dir: str) -> Optional[str]:
    """Download a single street view panorama."""
    from streetlevel import baidu

    sid = info.get("sid")
    if not sid or sid in [-1, -2]:
        return None

    image_name = os.path.join(output_dir, f"baidu_{sid}.png")
    if os.path.exists(image_name):
        return image_name

    for attempt in range(3):
        try:
            pano = baidu.find_panorama_by_id(sid)
            if pano is None:
                return None
            img = baidu.get_panorama(pano)
            img.save(image_name)
            return image_name
        except Exception:
            time.sleep(2 * (attempt + 1))
    return None


def _process_building(dir_path: str, api_key: str) -> None:
    """Process a single building: convert coords, find SIDs, download panoramas."""
    meta = load_meta_info(dir_path)
    if meta is None:
        return

    coords = meta.get("coordinates", [])
    if not coords:
        return

    output_dir = os.path.join(dir_path, "baidu_street_view")
    img_dir = os.path.join(output_dir, "baidu_street_view")
    if os.path.isdir(img_dir) and os.listdir(img_dir):
        return

    os.makedirs(output_dir, exist_ok=True)

    # Write nodes.txt
    nodes_txt = os.path.join(output_dir, "nodes.txt")
    with open(nodes_txt, "w") as f:
        for i, c in enumerate(coords):
            f.write(f"{i},0,{c['lon']},{c['lat']}\n")

    # Convert WGS84 → BD09 → BD09MC
    nodes = {}
    for i, c in enumerate(coords):
        bd09 = wgs84_to_bd09ll(c["lon"], c["lat"])
        try:
            bd09mc = _bd09_to_bd09mc(bd09[0], bd09[1], api_key)
            nodes[i] = _Point(i, bd09mc[0], bd09mc[1])
        except Exception as e:
            print(f"Coordinate conversion failed for node {i}: {e}")
            continue

    # Find SIDs
    with futures.ThreadPoolExecutor(max_workers=8) as executor:
        future_list = [executor.submit(_loc_to_sid, k, v.lng, v.lat) for k, v in nodes.items()]
        for future in futures.as_completed(future_list):
            k, sid, _, _ = future.result()
            if sid not in (-1, -2):
                nodes[k].sid = sid

    # Merge nodes without SID to nearest with SID
    nodes_ok = {k: v for k, v in nodes.items() if v.sid}
    nodes_no_sid = {k: v for k, v in nodes.items() if not v.sid}
    for nid, node in nodes_no_sid.items():
        best_sid, best_dist = None, float("inf")
        for k, v in nodes_ok.items():
            dist = (v.lng - node.lng) ** 2 + (v.lat - node.lat) ** 2
            if dist < best_dist:
                best_dist = dist
                best_sid = v.sid
        if best_sid:
            nodes[nid].sid = best_sid

    # Save SID info
    sid_info = {str(k): v.to_dict() for k, v in nodes.items()}
    sid_path = os.path.join(output_dir, "nodes_sid_wgs84.json")
    with open(sid_path, "w") as f:
        json.dump(sid_info, f, indent=4)

    # Download panoramas
    os.makedirs(img_dir, exist_ok=True)
    with futures.ThreadPoolExecutor(max_workers=16) as executor:
        futs = [executor.submit(_download_image_worker, k, v, img_dir) for k, v in sid_info.items()]
        for fut in tqdm(futures.as_completed(futs), total=len(futs), desc=f"Downloading {os.path.basename(dir_path)}"):
            fut.result()


def run(obj_save_path: str, *, baidu_api_key: str | None = None, **config_overrides) -> None:
    """Download street view panoramas for all buildings."""
    from urbanworld.config import get_config

    cfg = get_config(**config_overrides)
    api_key = baidu_api_key or cfg.baidu_map_api_key
    if not api_key:
        print("Error: BAIDU_MAP_API_KEY not set")
        return

    from urbanworld.common.parallel import iter_building_dirs

    dirs = iter_building_dirs(obj_save_path, require_meta=True)
    for d in tqdm(dirs, desc="Street view download"):
        try:
            _process_building(d, api_key)
        except Exception as e:
            print(f"Error processing {d}: {e}")
