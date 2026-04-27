"""UrbanWorld CLI — unified entry point for all pipeline stages."""

from __future__ import annotations

import click


@click.group()
@click.version_option(package_name="urbanworld")
def main():
    """UrbanWorld: generate textured 3D urban scenes from OpenStreetMap data."""


# ---------------------------------------------------------------------------
# OSM group
# ---------------------------------------------------------------------------

@main.group()
def osm():
    """Stage 0: Download and process OSM data via Blender."""


def _parse_bbox(ctx, param, value):
    parts = [float(x.strip()) for x in value.split(",")]
    if len(parts) != 4:
        raise click.BadParameter("bbox must be min_lat,min_lon,max_lat,max_lon")
    return tuple(parts)


@osm.command("download-buildings")
@click.option("--bbox", required=True, callback=_parse_bbox, help="min_lat,min_lon,max_lat,max_lon")
@click.option("--output", "obj_save_path", required=True, help="Output directory for building OBJ files")
@click.option("--osm-cache", "osm_save_path", required=True, help="OSM data cache directory")
@click.option("--export-path", default="", help="Combined scene export path")
@click.option("--default-level-height", type=float, default=3.0)
@click.option("--default-building-level", type=int, default=10)
def osm_download_buildings(bbox, obj_save_path, osm_save_path, export_path, default_level_height, default_building_level):
    """Download OSM building data and split into individual meshes."""
    from urbanworld.stage0_osm.download_building import run
    run(bbox, obj_save_path, osm_save_path,
        export_path=export_path,
        default_level_height=default_level_height,
        default_building_level=default_building_level)


@osm.command("download-terrain")
@click.option("--bbox", required=True, callback=_parse_bbox, help="min_lat,min_lon,max_lat,max_lon")
@click.option("--output", "obj_save_path", required=True)
@click.option("--osm-cache", "osm_save_path", required=True)
def osm_download_terrain(bbox, obj_save_path, osm_save_path):
    """Download OSM terrain data."""
    from urbanworld.stage0_osm.download_terrain import run
    run(bbox, obj_save_path, osm_save_path)


@osm.command("download-others")
@click.option("--bbox", required=True, callback=_parse_bbox, help="min_lat,min_lon,max_lat,max_lon")
@click.option("--output", "obj_save_path", required=True)
@click.option("--osm-cache", "osm_save_path", required=True)
def osm_download_others(bbox, obj_save_path, osm_save_path):
    """Download OSM non-building elements (roads, vegetation, water)."""
    from urbanworld.stage0_osm.download_others import run
    run(bbox, obj_save_path, osm_save_path)


@osm.command("update-data")
@click.option("--obj-save-path", required=True, help="Building data directory")
@click.option("--gable-geojson", required=True, help="GABLE GeoJSON file path")
def osm_update_data(obj_save_path, gable_geojson):
    """Enrich building heights from GABLE dataset."""
    from urbanworld.stage0_osm.update_data import run
    run(obj_save_path, gable_geojson)


@osm.command("preview")
@click.option("--obj-save-path", required=True)
def osm_preview(obj_save_path):
    """Render LOD1 3D preview images of each building."""
    from urbanworld.stage0_osm.preview_rendering import run
    run(obj_save_path)


# ---------------------------------------------------------------------------
# Street view group
# ---------------------------------------------------------------------------

@main.group()
def streetview():
    """Stage 1: Acquire and process street view imagery."""


@streetview.command("download")
@click.option("--obj-save-path", required=True)
def sv_download(obj_save_path):
    """Download Baidu street view panoramas for each building."""
    from urbanworld.stage1_streetview.download import run
    run(obj_save_path)


@streetview.command("crop")
@click.option("--obj-save-path", required=True)
@click.option("--batch-size", type=int, default=16)
def sv_crop(obj_save_path, batch_size):
    """Detect and crop buildings from street view images using OWL-ViT."""
    from urbanworld.stage1_streetview.find_and_crop import run
    run(obj_save_path, batch_size=batch_size)


# ---------------------------------------------------------------------------
# VLM group
# ---------------------------------------------------------------------------

@main.group()
def vlm():
    """Stage 2: VLM-based analysis of buildings."""


@vlm.command("annotate")
@click.option("--obj-save-path", required=True)
@click.option("--max-workers", type=int, default=32)
def vlm_annotate(obj_save_path, max_workers):
    """Classify building geometry from LOD1 renders via VLM."""
    from urbanworld.stage2_vlm.structure_annotation import run
    run(obj_save_path, max_workers=max_workers)


@vlm.command("assess")
@click.option("--obj-save-path", required=True)
@click.option("--max-workers", type=int, default=16)
def vlm_assess(obj_save_path, max_workers):
    """Assess quality of cropped building images via VLM."""
    from urbanworld.stage2_vlm.cropped_assessment import run
    run(obj_save_path, max_workers=max_workers)


@vlm.command("inpaint")
@click.option("--obj-save-path", required=True)
def vlm_inpaint(obj_save_path):
    """Preprocess street view images for inpainting."""
    from urbanworld.stage2_vlm.preprocess_inpainting import run
    run(obj_save_path)


# ---------------------------------------------------------------------------
# Imagine group
# ---------------------------------------------------------------------------

@main.group()
def imagine():
    """Stage 3: Building facade imagination and reflection."""


@imagine.command("generate")
@click.option("--obj-save-path", required=True)
@click.option("--max-workers", type=int, default=12)
def imagine_generate(obj_save_path, max_workers):
    """Generate building facade images from street views + structure annotations."""
    from urbanworld.stage3_imagination.imagine import run
    run(obj_save_path, max_workers=max_workers)


@imagine.command("reflect")
@click.option("--obj-save-path", required=True)
def imagine_reflect(obj_save_path):
    """Evaluate generated building images via VLM reflection."""
    from urbanworld.stage3_imagination.reflect import run
    run(obj_save_path)


@imagine.command("regen")
@click.option("--obj-save-path", required=True)
def imagine_regen(obj_save_path):
    """Regenerate building images that scored below threshold."""
    from urbanworld.stage3_imagination.reflect_regen import run
    run(obj_save_path)


# ---------------------------------------------------------------------------
# Mesh group
# ---------------------------------------------------------------------------

@main.group()
def mesh():
    """Stage 4: 3D mesh generation (requires Hunyuan3D)."""


@mesh.command("generate")
@click.option("--obj-save-path", required=True)
@click.option("--partition", type=int, default=None, help="Partition index (0-based) for parallel execution")
@click.option("--total-partitions", type=int, default=None, help="Total number of partitions")
def mesh_generate(obj_save_path, partition, total_partitions):
    """Generate textured 3D meshes from imagined building images."""
    from urbanworld.stage4_mesh.generate import run
    run(obj_save_path, partition=partition, total_partitions=total_partitions)


@mesh.command("paint")
@click.option("--obj-save-path", required=True)
@click.option("--partition", type=int, default=None)
@click.option("--total-partitions", type=int, default=None)
def mesh_paint(obj_save_path, partition, total_partitions):
    """Paint PBR textures on existing building meshes."""
    from urbanworld.stage4_mesh.paint import run
    run(obj_save_path, partition=partition, total_partitions=total_partitions)


# ---------------------------------------------------------------------------
# Assembly group
# ---------------------------------------------------------------------------

@main.group()
def assemble():
    """Stage 5: Scene assembly (requires Blender)."""


@assemble.command("organize")
@click.option("--obj-save-path", required=True)
@click.option("--output", required=True, help="Output GLTF file path")
def assemble_organize(obj_save_path, output):
    """Assemble all scene elements into a combined GLTF."""
    from urbanworld.stage5_assembly.organize import run
    run(obj_save_path, output)


@assemble.command("replace")
@click.option("--obj-save-path", required=True)
@click.option("--output", required=True, help="Output GLTF file path")
def assemble_replace(obj_save_path, output):
    """Replace placeholder meshes with generated textured meshes."""
    from urbanworld.stage5_assembly.replace_mesh import run
    run(obj_save_path, output)


@assemble.command("render")
@click.option("--obj-save-path", required=True)
def assemble_render(obj_save_path):
    """Render final scene objects."""
    from urbanworld.stage5_assembly.render import run
    run(obj_save_path)


if __name__ == "__main__":
    main()
