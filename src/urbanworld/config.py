"""Centralized configuration for the UrbanWorld pipeline."""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

load_dotenv()


def _env(key: str, default: str = "") -> str:
    return os.getenv(key, default)


@dataclass
class UrbanWorldConfig:
    """Pipeline configuration. Values are read from environment variables with fallback defaults."""

    # --- VLM API (OpenRouter, or any OpenAI-compatible endpoint) ---
    vlm_api_key: str = field(default_factory=lambda: _env("VLM_API_KEY") or _env("OPENROUTER_API_KEY"))
    vlm_base_url: str = field(default_factory=lambda: _env("VLM_BASE_URL", "https://openrouter.ai/api/v1"))
    vlm_model: str = field(default_factory=lambda: _env("VLM_MODEL", "openai/gpt-5-mini"))

    # --- Baidu Maps ---
    baidu_map_api_key: str = field(default_factory=lambda: _env("BAIDU_MAP_API_KEY"))

    # --- Blender ---
    blender_path: str = field(default_factory=lambda: _env("BLENDER_PATH", "blender"))
    blosm_addon_path: str = field(default_factory=lambda: _env("BLOSM_ADDON_PATH"))
    blosm_assets_path: str = field(default_factory=lambda: _env("BLOSM_ASSETS_PATH"))

    # --- Model paths ---
    owlvit_model_path: str = field(default_factory=lambda: _env("OWLVIT_MODEL_PATH"))
    hunyuan3d_path: str = field(default_factory=lambda: _env("HUNYUAN3D_PATH"))
    hunyuan3d_model_path: str = field(default_factory=lambda: _env("HUNYUAN3D_MODEL_PATH"))
    rmbg_model_path: str = field(default_factory=lambda: _env("RMBG_MODEL_PATH"))
    hf_home: str = field(default_factory=lambda: _env("HF_HOME"))

    # --- Environment generation (roads / parcels / trees) ---
    pb_map_path: str = field(default_factory=lambda: _env("PB_MAP_PATH"))
    euluc_gpkg_path: str = field(default_factory=lambda: _env("EULUC_GPKG_PATH"))
    road_texture_path: str = field(default_factory=lambda: _env("ROAD_TEXTURE_PATH"))
    ndvi_default_path: str = field(default_factory=lambda: _env("NDVI_DEFAULT_PATH"))

    # --- Processing defaults ---
    max_workers: int = 16
    max_retries: int = 3
    request_delay: float = 0.1

    # --- OSM defaults ---
    default_level_height: float = 3.0
    default_building_level: int = 10


def get_config(**overrides) -> UrbanWorldConfig:
    """Create a config instance, optionally overriding fields."""
    cfg = UrbanWorldConfig()
    for k, v in overrides.items():
        if v is not None and hasattr(cfg, k):
            setattr(cfg, k, v)
    return cfg
