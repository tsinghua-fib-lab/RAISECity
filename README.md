# UrbanWorld

Automated pipeline for generating textured 3D urban scenes from OpenStreetMap data.

Given a geographic bounding box, UrbanWorld downloads OSM building/terrain/road data, retrieves real-world street view imagery, uses VLMs to analyze and imagine building facades, generates 3D meshes with Hunyuan3D, and assembles everything into a final GLTF scene.

## Installation

### From source (recommended for development)

```bash
# Install uv (if not already installed)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Clone and install
cd urbanworld
uv sync                      # Core dependencies only
uv sync --extra all          # All optional dependencies
uv sync --extra osm --extra vlm  # Specific extras

# Run commands via uv
uv run urbanworld --help
```

### Available extras

| Extra | Packages | Needed for |
|---|---|---|
| `osm` | geopandas, pyproj, lxml | `urbanworld osm update-data` |
| `streetview` | streetlevel, opencv, loguru | `urbanworld streetview *` |
| `vlm` | openai | `urbanworld vlm *`, `urbanworld imagine *` |
| `detection` | torch, transformers | `urbanworld streetview crop` |
| `mesh` | trimesh, torch, transformers | `urbanworld mesh *` |
| `catalog` | openpyxl | Building catalog export |

### From PyPI (after publishing)

```bash
pip install urbanworld
pip install "urbanworld[all]"
```

### External Requirements

- **Blender 3.2+** — Required for OSM download and scene assembly stages. Install separately and set `BLENDER_PATH`.
- **blosm addon** — Blender addon for OSM import. Set `BLOSM_ADDON_PATH` to the zip file.
- **Hunyuan3D 2.1** — Required for mesh generation (optional). Set `HUNYUAN3D_PATH`.

## Configuration

Copy `.env.example` to `.env` and fill in your values:

```bash
cp .env.example .env
```

Key environment variables:

| Variable | Description |
|---|---|
| `OPENROUTER_API_KEY` | API key for VLM inference (OpenRouter) |
| `BAIDU_MAP_API_KEY` | API key for Baidu street view |
| `BLENDER_PATH` | Path to Blender executable |
| `BLOSM_ADDON_PATH` | Path to blosm.zip addon |
| `OWLVIT_MODEL_PATH` | Path to local OWL-ViT model |
| `HUNYUAN3D_PATH` | Path to Hunyuan3D installation |
| `HUNYUAN3D_MODEL_PATH` | Path to Hunyuan3D model weights |

## Usage

### CLI

```bash
# Stage 0: Download OSM data
urbanworld osm download-buildings --bbox 39.996,116.309,40.012,116.334 --output ./output/ --osm-cache ./osm_cache/
urbanworld osm download-terrain   --bbox 39.996,116.309,40.012,116.334 --output ./output/ --osm-cache ./osm_cache/
urbanworld osm update-data        --obj-save-path ./output/ --gable-geojson ./GABLE/buildings.geojson
urbanworld osm preview            --obj-save-path ./output/

# Stage 1: Street view acquisition
urbanworld streetview download     --obj-save-path ./output/
urbanworld streetview crop         --obj-save-path ./output/ --batch-size 16

# Stage 2: VLM analysis
urbanworld vlm annotate            --obj-save-path ./output/
urbanworld vlm assess              --obj-save-path ./output/

# Stage 3: Building imagination
urbanworld imagine generate        --obj-save-path ./output/
urbanworld imagine reflect         --obj-save-path ./output/
urbanworld imagine regen           --obj-save-path ./output/

# Stage 4: 3D mesh generation (requires Hunyuan3D)
urbanworld mesh generate           --obj-save-path ./output/
urbanworld mesh generate           --obj-save-path ./output/ --partition 0 --total-partitions 8  # parallel

# Stage 5: Scene assembly
urbanworld assemble organize       --obj-save-path ./output/ --output ./scene/combined.gltf
```

### Python API

```python
from urbanworld.stage2_vlm.structure_annotation import run as annotate
from urbanworld.common.vlm import VLMClient
from urbanworld.common.geo import wgs84_to_bd09ll, haversine_distance

# Run a pipeline stage
annotate("./output/", max_workers=16)

# Use utilities directly
client = VLMClient(model="openai/gpt-5-mini")
result = client.infer("Describe this building.", images=["building.png"])
```

## Pipeline Architecture

```
Stage 0: OSM Download          (Blender + blosm)
    ↓
Stage 1: Street View           (Baidu API + OWL-ViT)
    ↓
Stage 2: VLM Analysis          (OpenRouter API)
    ↓
Stage 3: Imagination            (VLM generation + reflection)
    ↓
Stage 4: Mesh Generation        (Hunyuan3D, optional)
    ↓
Stage 5: Scene Assembly         (Blender)
```

## License

MIT
