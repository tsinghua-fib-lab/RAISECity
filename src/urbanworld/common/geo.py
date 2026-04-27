"""Coordinate transform utilities: WGS84 / GCJ-02 / BD-09 / BD-09MC and distance calculations."""

from __future__ import annotations

import math
from typing import Tuple

# --- Constants ---
_X_PI = 3.14159265358979324 * 3000.0 / 180.0
_PI = 3.1415926535897932384626
_A = 6378245.0  # semi-major axis
_EE = 0.00669342162296594323  # eccentricity squared
_EARTH_RADIUS = 6370996.81

_MCBAND = [12890594.86, 8362377.87, 5591021, 3481989.83, 1678043.12, 0]
_MC2LL = [
    [1.410526172116255e-8, 0.00000898305509648872, -1.9939833816331, 200.9824383106796, -187.2403703815547, 91.6087516669843, -23.38765649603339, 2.57121317296198, -0.03801003308653, 17337981.2],
    [-7.435856389565537e-9, 0.000008983055097726239, -0.78625201886289, 96.32687599759846, -1.85204757529826, -59.36935905485877, 47.40033549296737, -16.50741931063887, 2.28786674699375, 10260144.86],
    [-3.030883460898826e-8, 0.00000898305509983578, 0.30071316287616, 59.74293618442277, 7.357984074871, -25.38371002664745, 13.45380521110908, -3.29883767235584, 0.32710905363475, 6856817.37],
    [-1.981981304930552e-8, 0.000008983055099779535, 0.03278182852591, 40.31678527705744, 0.65659298677277, -4.44255534477492, 0.85341911805263, 0.12923347998204, -0.04625736007561, 4482777.06],
    [3.09191371068437e-9, 0.000008983055096812155, 0.00006995724062, 23.10934304144901, -0.00023663490511, -0.6321817810242, -0.00663494467273, 0.03430082397953, -0.00466043876332, 2555164.4],
    [2.890871144776878e-9, 0.000008983055095805407, -3.068298e-8, 7.47137025468032, -0.00000353937994, -0.02145144861037, -0.00001234426596, 0.00010322952773, -0.00000323890364, 826088.5],
]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _transformlat(lng: float, lat: float) -> float:
    ret = -100.0 + 2.0 * lng + 3.0 * lat + 0.2 * lat * lat + 0.1 * lng * lat + 0.2 * math.sqrt(math.fabs(lng))
    ret += (20.0 * math.sin(6.0 * lng * _PI) + 20.0 * math.sin(2.0 * lng * _PI)) * 2.0 / 3.0
    ret += (20.0 * math.sin(lat * _PI) + 40.0 * math.sin(lat / 3.0 * _PI)) * 2.0 / 3.0
    ret += (160.0 * math.sin(lat / 12.0 * _PI) + 320 * math.sin(lat * _PI / 30.0)) * 2.0 / 3.0
    return ret


def _transformlng(lng: float, lat: float) -> float:
    ret = 300.0 + lng + 2.0 * lat + 0.1 * lng * lng + 0.1 * lng * lat + 0.1 * math.sqrt(math.fabs(lng))
    ret += (20.0 * math.sin(6.0 * lng * _PI) + 20.0 * math.sin(2.0 * lng * _PI)) * 2.0 / 3.0
    ret += (20.0 * math.sin(lng * _PI) + 40.0 * math.sin(lng / 3.0 * _PI)) * 2.0 / 3.0
    ret += (150.0 * math.sin(lng / 12.0 * _PI) + 300.0 * math.sin(lng / 30.0 * _PI)) * 2.0 / 3.0
    return ret


def out_of_china(lng: float, lat: float) -> bool:
    """Return True if the point is outside mainland China."""
    return not (73.66 < lng < 135.05 and 3.86 < lat < 53.55)


# ---------------------------------------------------------------------------
# Coordinate system conversions
# ---------------------------------------------------------------------------

def gcj02_to_bd09(lng: float, lat: float) -> Tuple[float, float]:
    """GCJ-02 (Google/Amap) → BD-09 (Baidu)."""
    z = math.sqrt(lng * lng + lat * lat) + 0.00002 * math.sin(lat * _X_PI)
    theta = math.atan2(lat, lng) + 0.000003 * math.cos(lng * _X_PI)
    bd_lng = z * math.cos(theta) + 0.0065
    bd_lat = z * math.sin(theta) + 0.006
    return bd_lng, bd_lat


def bd09_to_gcj02(bd_lon: float, bd_lat: float) -> Tuple[float, float]:
    """BD-09 (Baidu) → GCJ-02 (Google/Amap)."""
    x = bd_lon - 0.0065
    y = bd_lat - 0.006
    z = math.sqrt(x * x + y * y) - 0.00002 * math.sin(y * _X_PI)
    theta = math.atan2(y, x) - 0.000003 * math.cos(x * _X_PI)
    return z * math.cos(theta), z * math.sin(theta)


def wgs84_to_gcj02(lng: float, lat: float) -> Tuple[float, float]:
    """WGS-84 → GCJ-02 (Mars coordinates)."""
    if out_of_china(lng, lat):
        return lng, lat
    dlat = _transformlat(lng - 105.0, lat - 35.0)
    dlng = _transformlng(lng - 105.0, lat - 35.0)
    radlat = lat / 180.0 * _PI
    magic = math.sin(radlat)
    magic = 1 - _EE * magic * magic
    sqrtmagic = math.sqrt(magic)
    dlat = (dlat * 180.0) / ((_A * (1 - _EE)) / (magic * sqrtmagic) * _PI)
    dlng = (dlng * 180.0) / (_A / sqrtmagic * math.cos(radlat) * _PI)
    return lng + dlng, lat + dlat


def gcj02_to_wgs84(lng: float, lat: float) -> Tuple[float, float]:
    """GCJ-02 → WGS-84."""
    if out_of_china(lng, lat):
        return lng, lat
    dlat = _transformlat(lng - 105.0, lat - 35.0)
    dlng = _transformlng(lng - 105.0, lat - 35.0)
    radlat = lat / 180.0 * _PI
    magic = math.sin(radlat)
    magic = 1 - _EE * magic * magic
    sqrtmagic = math.sqrt(magic)
    dlat = (dlat * 180.0) / ((_A * (1 - _EE)) / (magic * sqrtmagic) * _PI)
    dlng = (dlng * 180.0) / (_A / sqrtmagic * math.cos(radlat) * _PI)
    mglat = lat + dlat
    mglng = lng + dlng
    return lng * 2 - mglng, lat * 2 - mglat


def wgs84_to_bd09ll(lon: float, lat: float) -> Tuple[float, float]:
    """WGS-84 → BD-09 (shortcut via GCJ-02)."""
    gcj_lon, gcj_lat = wgs84_to_gcj02(lon, lat)
    return gcj02_to_bd09(gcj_lon, gcj_lat)


def bd09ll_to_wgs84(bd_lon: float, bd_lat: float) -> Tuple[float, float]:
    """BD-09 → WGS-84 (shortcut via GCJ-02)."""
    gcj_lon, gcj_lat = bd09_to_gcj02(bd_lon, bd_lat)
    return gcj02_to_wgs84(gcj_lon, gcj_lat)


def bd09mc_to_bd09ll(x: float, y: float) -> Tuple[float, float]:
    """BD-09MC (Baidu Mercator meters) → BD-09 (lat/lon)."""
    cF = None
    for i in range(len(_MCBAND)):
        if y > _MCBAND[i]:
            cF = _MC2LL[i]
            break
    if cF is None:
        cF = _MC2LL[-1]
    x_temp = cF[0] + cF[1] * x
    cC = y / cF[9]
    y_temp = cF[2] + cF[3] * cC + cF[4] * cC**2 + cF[5] * cC**3 + cF[6] * cC**4 + cF[7] * cC**5 + cF[8] * cC**6
    return x_temp, y_temp


# ---------------------------------------------------------------------------
# Distance calculations
# ---------------------------------------------------------------------------

def haversine_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Return the great-circle distance in **meters** between two WGS-84 points."""
    R = 6371000
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2) ** 2
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def wgs84_to_meter(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    """Alias for haversine_distance (lon/lat argument order for backwards compat)."""
    return haversine_distance(lat1, lon1, lat2, lon2)


def lat_lng_span_to_distance(lat_span: float, lng_span: float, latitude: float) -> Tuple[float, float]:
    """Convert lat/lng spans to approximate meters at a given latitude."""
    R = 6378137
    lat_distance = (lat_span * (_PI / 180)) * R
    lng_distance = (lng_span * (_PI / 180)) * R * math.cos(math.radians(latitude))
    return abs(lat_distance), abs(lng_distance)
