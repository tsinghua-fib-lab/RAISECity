"""UrbanWorld CLI — unified entry point for all pipeline stages."""

from __future__ import annotations

import click

from urbanworld.evaluation.cli import evaluation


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
@click.option("--road-blend", default=None,
              help="Optional .blend from `env roads`; Roads/Junctions collections appended")
@click.option("--parcel-blend", default=None,
              help="Optional .blend from `env parcel-mesh`; LandParcels collection appended")
@click.option("--tree-json", default=None,
              help="Optional JSON from `env trees`")
@click.option("--tree-mesh", default=None,
              help="Optional tree base mesh (.glb/.fbx/.obj) for linked-mesh instancing")
def assemble_organize(obj_save_path, output, road_blend, parcel_blend, tree_json, tree_mesh):
    """Assemble all scene elements into a combined GLTF."""
    from urbanworld.stage5_assembly.organize import run
    run(obj_save_path, output,
        road_blend=road_blend, parcel_blend=parcel_blend,
        tree_json=tree_json, tree_mesh=tree_mesh)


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


# ---------------------------------------------------------------------------
# Environment generation group (roads / land parcels / trees)
# ---------------------------------------------------------------------------

def _parse_bbox_lonlat(ctx, param, value):
    """Parse min_lon,min_lat,max_lon,max_lat (geopandas convention)."""
    parts = [float(x.strip()) for x in value.split(",")]
    if len(parts) != 4:
        raise click.BadParameter("bounds must be min_lon,min_lat,max_lon,max_lat")
    min_lon, min_lat, max_lon, max_lat = parts
    if min_lon >= max_lon or min_lat >= max_lat:
        raise click.BadParameter("min_lon < max_lon and min_lat < max_lat required")
    return (min_lon, min_lat, max_lon, max_lat)


@main.group()
def env():
    """Environment generation (roads / land parcels / trees)."""


@env.command("osm-to-pb")
@click.option("--bbox", required=True, callback=_parse_bbox,
              help="min_lat,min_lon,max_lat,max_lon (matches stage0_osm)")
@click.option("--output", "output_pb", required=True, help="Output .pb path")
@click.option("--projection", default=None,
              help="Override pyproj projection (default: local tmerc at the reference / bbox center)")
@click.option("--ref-lat", type=float, default=None)
@click.option("--ref-lon", type=float, default=None)
@click.option("--name", default="urbanworld_map", help="City name embedded in the resulting Map")
@click.option("--osm-cache-path", "osm_cache_path", default=None,
              help="Optional GeoJSON path to dump the intermediate OSM topology")
def env_osm_to_pb(bbox, output_pb, projection, ref_lat, ref_lon, name, osm_cache_path):
    """Build a pycityproto Map .pb from an OSM bbox using mosstool."""
    from urbanworld.environment.osm_to_pb import run
    run(
        bbox, output_pb,
        projection=projection, ref_lat=ref_lat, ref_lon=ref_lon,
        name=name, osm_cache_path=osm_cache_path,
    )


@env.command("roads")
@click.option("--pb", "pb_path", required=True, help="Path to .pb (pycityproto Map) file")
@click.option("--output", required=True, help="Output .blend path")
@click.option("--projection", required=True,
              help="pyproj projection string (must match osm-to-pb)")
@click.option("--ref-lat", type=float, required=True)
@click.option("--ref-lon", type=float, required=True)
@click.option("--texture", default=None, help="Optional albedo PNG; falls back to procedural")
@click.option("--road-height", type=float, default=0.2)
@click.option("--texture-repeat", type=float, default=10.0)
@click.option("--max-roads", type=int, default=0, help="0 = unlimited")
@click.option("--max-junctions", type=int, default=0, help="0 = unlimited")
def env_roads(pb_path, output, projection, ref_lat, ref_lon, texture,
              road_height, texture_repeat, max_roads, max_junctions):
    """Build the road-network mesh from a .pb file."""
    from urbanworld.environment.road_network import run
    run(
        pb_path, output,
        projection=projection, ref_lat=ref_lat, ref_lon=ref_lon,
        texture=texture,
        road_height=road_height, texture_repeat=texture_repeat,
        max_roads=max_roads, max_junctions=max_junctions,
    )


@env.command("parcel-filter")
@click.option("--input", "input_path", required=True, help="Input gpkg (e.g. EULUC_China_20.gpkg)")
@click.option("--output", "output_path", required=True, help="Output filtered gpkg")
@click.option("--bounds", required=True, callback=_parse_bbox_lonlat,
              help="min_lon,min_lat,max_lon,max_lat (geopandas convention)")
def env_parcel_filter(input_path, output_path, bounds):
    """Filter a country-wide land-use gpkg to a target bbox."""
    from urbanworld.environment.parcel_filter import run
    run(input_path, output_path, bounds)


@env.command("parcel-mesh")
@click.option("--input", "input_gpkg", required=True, help="Filtered gpkg (output of `parcel-filter`)")
@click.option("--output", "output_blend", required=True, help="Output .blend path")
@click.option("--ref-lat", type=float, required=True)
@click.option("--ref-lon", type=float, required=True)
@click.option("--parcel-height", type=float, default=0.1)
@click.option("--texture-repeat", type=float, default=50.0)
@click.option("--max-parcels-per-class", type=int, default=0, help="0 = unlimited")
def env_parcel_mesh(input_gpkg, output_blend, ref_lat, ref_lon,
                    parcel_height, texture_repeat, max_parcels_per_class):
    """Build the land-parcel mesh from a filtered gpkg."""
    from urbanworld.environment.parcel_mesh import run
    run(
        input_gpkg, output_blend,
        ref_lat=ref_lat, ref_lon=ref_lon,
        parcel_height=parcel_height, texture_repeat=texture_repeat,
        max_parcels_per_class=max_parcels_per_class,
    )


@env.command("trees")
@click.option("--input", "input_path", required=True, help="NDVI GeoTIFF")
@click.option("--output", "output_path", required=True, help="Output JSON")
@click.option("--threshold", type=float, default=None)
@click.option("--ref-lat", type=float, required=True)
@click.option("--ref-lon", type=float, required=True)
@click.option("--z-offset", type=float, default=None)
@click.option("--random-offset", type=float, default=None)
@click.option("--scale-min", type=float, default=None)
@click.option("--scale-max", type=float, default=None)
@click.option("--scale-distribution",
              type=click.Choice(["uniform", "normal", "ndvi", "ndvi_normal"]),
              default=None)
@click.option("--scale-normal-std", type=float, default=None)
@click.option("--scale-ndvi-influence", type=float, default=None)
@click.option("--num-types", "num_tree_types", type=int, default=None)
@click.option("--noise-scale", type=float, default=None)
@click.option("--noise-octaves", type=int, default=None)
@click.option("--noise-persistence", type=float, default=None)
@click.option("--ndvi-influence", type=float, default=None)
@click.option("--density-mode", is_flag=True)
@click.option("--visualize", is_flag=True)
@click.option("--visualize-heatmap", is_flag=True)
@click.option("--save-plot", default=None)
@click.option("--heatmap-grid", type=float, default=None)
def env_trees(**kwargs):
    """Generate tree positions JSON from an NDVI GeoTIFF."""
    from urbanworld.environment.tree_positions import run
    # Pass through only the kwargs the user actually set; fall back to DEFAULTS otherwise.
    overrides = {k: v for k, v in kwargs.items() if v is not None and not isinstance(v, bool)}
    flags = {k: v for k, v in kwargs.items() if isinstance(v, bool)}

    input_path = overrides.pop("input_path")
    output_path = overrides.pop("output_path")
    ref_lat = overrides.pop("ref_lat")
    ref_lon = overrides.pop("ref_lon")
    run(
        input_path, output_path,
        ref_lat=ref_lat, ref_lon=ref_lon,
        **overrides, **flags,
    )


@env.command("install-blender-deps")
@click.option("--blender", default=None, help="Override BLENDER_PATH")
def env_install_blender_deps(blender):
    """Install road/parcel/tree deps into Blender's bundled Python."""
    from urbanworld.environment.install_deps import run
    run(blender_path=blender)


main.add_command(evaluation)


if __name__ == "__main__":
    main()
