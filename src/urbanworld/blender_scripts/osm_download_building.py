"""Blender script: Download and divide OSM building data.

Run via: blender -b -P osm_download_building.py -- <args>
The urbanworld package must be on PYTHONPATH (set by the CLI wrapper).
"""
import sys
import os

# Inject urbanworld package path for shared module access
_pkg_path = os.environ.get("URBANWORLD_PKG_PATH", "")
if _pkg_path and _pkg_path not in sys.path:
    sys.path.insert(0, _pkg_path)

import bpy
import shutil
import argparse
import numpy as np
import json
import xml.etree.ElementTree as ET


def filter_and_merge_path_road(object_filepath):
    bpy.ops.object.select_all(action='DESELECT')
    count = 0
    for obj in bpy.context.scene.objects:
        if ('path' in obj.name or 'road' in obj.name) and 'building' not in obj.name:
            obj.select_set(True)
            count += 1
    if bpy.context.selected_objects:
        bpy.context.view_layer.objects.active = bpy.context.selected_objects[0]
        bpy.ops.object.join()
        merged_obj = bpy.context.object
        merged_obj.name = 'map.osm_path_road'
        merged_obj.data.name = 'map.osm_path_road'
    if count > 0:
        bpy.ops.export_scene.obj(filepath=object_filepath, use_selection=True)


def filter_and_merge_vegetation(object_filepath):
    bpy.ops.object.select_all(action='DESELECT')
    count = 0
    for obj in bpy.context.scene.objects:
        if 'vegetation' in obj.name and 'building' not in obj.name:
            obj.select_set(True)
            count += 1
    if bpy.context.selected_objects:
        bpy.context.view_layer.objects.active = bpy.context.selected_objects[0]
        bpy.ops.object.join()
        merged_obj = bpy.context.object
        merged_obj.name = 'map.osm_vegetation'
        merged_obj.data.name = 'map.osm_vegetation'
    if count > 0:
        bpy.ops.export_scene.obj(filepath=object_filepath, use_selection=True)


def filter_and_merge_forest(object_filepath):
    bpy.ops.object.select_all(action='DESELECT')
    count = 0
    for obj in bpy.context.scene.objects:
        if 'forest' in obj.name and 'building' not in obj.name:
            obj.select_set(True)
            count += 1
    if bpy.context.selected_objects:
        bpy.context.view_layer.objects.active = bpy.context.selected_objects[0]
        bpy.ops.object.join()
        merged_obj = bpy.context.object
        merged_obj.name = 'map.osm_forest'
        merged_obj.data.name = 'map.osm_forest'
    if count > 0:
        bpy.ops.export_scene.obj(filepath=object_filepath, use_selection=True)


def filter_and_merge_water(object_filepath):
    bpy.ops.object.select_all(action='DESELECT')
    count = 0
    for obj in bpy.context.scene.objects:
        if 'water' in obj.name and 'building' not in obj.name:
            obj.select_set(True)
            count += 1
    if bpy.context.selected_objects:
        bpy.context.view_layer.objects.active = bpy.context.selected_objects[0]
        bpy.ops.object.join()
        merged_obj = bpy.context.object
        merged_obj.name = 'map.osm_water'
        merged_obj.data.name = 'map.osm_water'
    if count > 0:
        bpy.ops.export_scene.obj(filepath=object_filepath, use_selection=True)


def filter_and_merge_area(object_filepath):
    bpy.ops.object.select_all(action='DESELECT')
    count = 0
    for obj in bpy.context.scene.objects:
        if 'area' in obj.name and 'building' not in obj.name:
            obj.select_set(True)
            count += 1
    if bpy.context.selected_objects:
        bpy.context.view_layer.objects.active = bpy.context.selected_objects[0]
        bpy.ops.object.join()
        merged_obj = bpy.context.object
        merged_obj.name = 'map.osm_area'
        merged_obj.data.name = 'map.osm_area'
    if count > 0:
        bpy.ops.export_scene.obj(filepath=object_filepath, use_selection=True)


def download_area(min_lat, max_lat, min_long, max_long, fp):
    bpy.data.scenes["Scene"].blosm.maxLat = max_lat
    bpy.data.scenes["Scene"].blosm.minLat = min_lat
    bpy.data.scenes["Scene"].blosm.maxLon = max_long
    bpy.data.scenes["Scene"].blosm.minLon = min_long
    bpy.ops.blosm.import_data()
    bpy.ops.export_scene.obj(filepath=fp)


def extract_building_metadata(osm_file, default_building_height, default_building_level):
    tree = ET.parse(osm_file)
    root = tree.getroot()

    node_coords = {}
    for node in root.findall('node'):
        node_id = node.attrib['id']
        lat = float(node.attrib.get('lat', 0))
        lon = float(node.attrib.get('lon', 0))
        node_coords[node_id] = {'lat': lat, 'lon': lon}

    building_metadata = {}
    building_counter = 1

    for way in root.findall('way'):
        building = False
        building_info = {
            'id': way.attrib['id'], 'name': None, 'building_type': None,
            'height': None, 'levels': None, 'calculated_height': None,
            'address': {}, 'coordinates': [], 'center_lat': None, 'center_lon': None,
            'amenity': None, 'use': None, 'material': None, 'roof_material': None,
            'roof_shape': None, 'color': None, 'construction_year': None,
            'architect': None, 'operator': None, 'website': None, 'phone': None,
            'opening_hours': None, 'wheelchair': None, 'shop_type': None,
            'office_type': None, 'religion': None, 'denomination': None,
            'capacity': None, 'bin_number': None, 'description': None,
        }

        for nd in way.findall('nd'):
            node_id = nd.attrib['ref']
            if node_id in node_coords:
                building_info['coordinates'].append(node_coords[node_id])

        if building_info['coordinates']:
            lats = [c['lat'] for c in building_info['coordinates']]
            lons = [c['lon'] for c in building_info['coordinates']]
            building_info['center_lat'] = sum(lats) / len(lats)
            building_info['center_lon'] = sum(lons) / len(lons)

        for tag in way.findall('tag'):
            key, value = tag.attrib['k'], tag.attrib['v']
            if key == 'building':
                building = True
                building_info['building_type'] = value
            elif key == 'name':
                building_info['name'] = value
            elif key == 'height':
                try:
                    h = value.replace('m', '').replace('ft', '').strip()
                    h = float(h)
                    if 'ft' in value:
                        h *= 0.3048
                    building_info['height'] = h
                except ValueError:
                    pass
            elif key == 'building:levels':
                try:
                    building_info['levels'] = int(value)
                except ValueError:
                    pass
            elif key.startswith('addr:'):
                building_info['address'][key.replace('addr:', '')] = value

        if building:
            building_name = f"buildings.{building_counter:03d}"
            if building_info['height'] is not None and building_info['height'] > 0:
                building_info['calculated_height'] = building_info['height']
            elif building_info['levels'] is not None and building_info['levels'] > 0:
                building_info['calculated_height'] = building_info['levels'] * default_building_height
            else:
                building_info['calculated_height'] = default_building_level * default_building_height

            building_metadata[building_name] = building_info

            if building_info["name"] == "\u4e2d\u592e\u4e3b\u697c":
                building_counter += 1

            building_counter += 1

    return building_metadata


def export_building_metadata_to_csv(building_metadata, output_path):
    import csv
    csv_file = os.path.join(output_path, "building_metadata.csv")
    with open(csv_file, 'w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        header = [
            'building_name', 'osm_id', 'name', 'building_type', 'center_lat', 'center_lon',
            'height', 'levels', 'calculated_height', 'amenity', 'use', 'material',
            'roof_material', 'roof_shape', 'color', 'construction_year', 'architect',
            'operator', 'website', 'phone', 'opening_hours', 'wheelchair',
            'shop_type', 'office_type', 'religion', 'denomination', 'capacity',
            'bin_number', 'description', 'addr_housenumber', 'addr_street',
            'addr_city', 'addr_postcode', 'coordinate_count'
        ]
        writer.writerow(header)
        for building_name, info in building_metadata.items():
            row = [
                building_name, info['id'], info['name'], info['building_type'],
                info['center_lat'], info['center_lon'], info['height'], info['levels'],
                info['calculated_height'], info['amenity'], info['use'], info['material'],
                info['roof_material'], info['roof_shape'], info['color'], info['construction_year'],
                info['architect'], info['operator'], info['website'], info['phone'],
                info['opening_hours'], info['wheelchair'], info['shop_type'], info['office_type'],
                info['religion'], info['denomination'], info['capacity'], info['bin_number'],
                info['description'], info['address'].get('housenumber'),
                info['address'].get('street'), info['address'].get('city'),
                info['address'].get('postcode'), len(info['coordinates'])
            ]
            writer.writerow(row)


def export_building_geojson(building_metadata, output_path):
    geojson = {"type": "FeatureCollection", "features": []}
    for building_name, info in building_metadata.items():
        if info['coordinates'] and len(info['coordinates']) >= 3:
            coordinates = [[c['lon'], c['lat']] for c in info['coordinates']]
            if coordinates[0] != coordinates[-1]:
                coordinates.append(coordinates[0])
            feature = {
                "type": "Feature",
                "geometry": {"type": "Polygon", "coordinates": [coordinates]},
                "properties": {
                    "building_name": building_name, "osm_id": info['id'],
                    "name": info['name'], "building_type": info['building_type'],
                    "center_lat": info['center_lat'], "center_lon": info['center_lon'],
                    "calculated_height": info['calculated_height'],
                    "height": info['height'], "levels": info['levels'],
                },
            }
            geojson["features"].append(feature)
    with open(os.path.join(output_path, "buildings.geojson"), 'w', encoding='utf-8') as f:
        json.dump(geojson, f, indent=2, ensure_ascii=False)


def save_building_meta_info(building_metadata, building_name, output_dir):
    corresponding_key = None
    for key in building_metadata.keys():
        if key in building_name:
            corresponding_key = key
            break
    if corresponding_key is None:
        return
    meta_info = building_metadata[corresponding_key].copy()
    meta_file = os.path.join(output_dir, 'meta_info.json')
    with open(meta_file, 'w', encoding='utf-8') as f:
        json.dump(meta_info, f, indent=4, ensure_ascii=False)


def download_divide(max_lat, min_lat, max_long, min_long, obj_save_path, osm_save_path,
                    mtl_file, png_file, addonpath, asset_save_path, export_path,
                    default_level_height, default_building_level):
    fp = obj_save_path + 'map.obj'

    os.makedirs(obj_save_path, exist_ok=True)
    os.makedirs(osm_save_path, exist_ok=True)

    bpy.ops.preferences.addon_install(filepath=addonpath)
    bpy.ops.preferences.addon_enable(module="blosm")

    bpy.context.preferences.addons['blosm'].preferences.dataDir = osm_save_path
    bpy.context.preferences.addons['blosm'].preferences.assetsDir = asset_save_path
    bpy.context.preferences.addons['blosm'].preferences.googleMapsApiKey = ""

    bpy.data.scenes["Scene"].blosm.dataType = 'osm'
    bpy.data.scenes["Scene"].blosm.relativeToInitialImport = True

    download_area(min_lat, max_lat, min_long, max_long, fp)

    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete(use_global=False)
    bpy.ops.import_scene.obj(filepath=fp)

    imported_objects = bpy.context.selected_objects
    if not imported_objects:
        print("Error: No objects were imported.")
        return

    for obj in imported_objects:
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)
        bpy.ops.object.mode_set(mode='EDIT')
        bpy.ops.mesh.separate(type='LOOSE')
        bpy.ops.mesh.select_all(action='SELECT')
        bpy.ops.mesh.quads_convert_to_tris()
        bpy.ops.object.mode_set(mode='OBJECT')

    bpy.context.view_layer.update()

    osm_file = osm_save_path + 'osm/map.osm'
    building_metadata = extract_building_metadata(osm_file, default_level_height, default_building_level)
    export_building_metadata_to_csv(building_metadata, obj_save_path)
    export_building_geojson(building_metadata, obj_save_path)

    building_heights = {name: info['calculated_height'] for name, info in building_metadata.items()}

    obj_area_list = []
    for obj in bpy.context.selected_objects:
        if 'profile' not in obj.name and 'buildings' in obj.name:
            obj_area_list.append((obj.name, obj.dimensions.x * obj.dimensions.z))

    for obj in bpy.context.selected_objects:
        if 'profile' not in obj.name:
            if 'buildings' in obj.name:
                for b in building_heights.keys():
                    if b in obj.name:
                        obj.dimensions.y = building_heights[b]
                        obj_area_list_sorted = sorted(obj_area_list, key=lambda x: x[1])
                        if obj_area_list_sorted.index((obj.name, obj.dimensions.x * obj.dimensions.z)) < max(1, int(0.1 * len(obj_area_list_sorted))):
                            obj.dimensions.y = max(obj.dimensions.x, obj.dimensions.y, obj.dimensions.z)
                        break

            bpy.context.view_layer.objects.active = obj
            bpy.ops.object.mode_set(mode='OBJECT')
            obj.select_set(True)
            bpy.ops.object.mode_set(mode='EDIT')
            bpy.ops.mesh.select_all(action='SELECT')

            override = bpy.context.copy()
            for area in bpy.context.screen.areas:
                if area.type == 'IMAGE_EDITOR':
                    override['area'] = area
                    override['region'] = area.regions[-1]
                    override['space_data'] = area.spaces.active
                    break
            if 'building' in obj.name:
                bpy.ops.uv.smart_project(override)

            bpy.ops.object.mode_set(mode='OBJECT')
            if 'building' in obj.name:
                object_dir = os.path.join(obj_save_path, obj.name)
                os.makedirs(object_dir, exist_ok=True)
                object_filepath = os.path.join(object_dir, "mesh.obj")
                bpy.context.view_layer.objects.active = obj
                bpy.ops.object.select_all(action='DESELECT')
                obj.select_set(True)
                bpy.ops.export_scene.obj(filepath=object_filepath, use_selection=True)
                save_building_meta_info(building_metadata, obj.name, object_dir)
                shutil.copy(mtl_file, object_dir)
                shutil.copy(png_file, object_dir)

    bpy.context.view_layer.update()

    for name, merge_fn in [
        ('map.osm_path_road', filter_and_merge_path_road),
        ('map.osm_vegetation', filter_and_merge_vegetation),
        ('map.osm_forest', filter_and_merge_forest),
        ('map.osm_water', filter_and_merge_water),
        ('map.osm_area', filter_and_merge_area),
    ]:
        d = os.path.join(obj_save_path, name)
        os.makedirs(d, exist_ok=True)
        merge_fn(os.path.join(d, "mesh.obj"))

    bpy.context.view_layer.update()
    os.makedirs(export_path, exist_ok=True)
    bpy.ops.export_scene.obj(filepath=export_path + 'mesh.obj')


if __name__ == '__main__':
    opt = argparse.ArgumentParser()
    opt.add_argument("--max_lat", type=float, default=40.001)
    opt.add_argument("--min_lat", type=float, default=39.998)
    opt.add_argument("--max_lon", type=float, default=116.327)
    opt.add_argument("--min_lon", type=float, default=116.326)
    opt.add_argument("--obj_save_path", type=str, default='')
    opt.add_argument("--osm_save_path", type=str, default='')
    opt.add_argument("--mtl_file", type=str, default='')
    opt.add_argument("--png_file", type=str, default='')
    opt.add_argument("--addonpath", type=str, default='')
    opt.add_argument("--asset_save_path", type=str, default="")
    opt.add_argument("--export_path", type=str, default="")
    opt.add_argument("--default_level_height", type=float, default=3.0)
    opt.add_argument("--default_building_level", type=int, default=3)
    argv = sys.argv[sys.argv.index("--") + 1:]
    opt = opt.parse_args(argv)
    download_divide(
        opt.max_lat, opt.min_lat, opt.max_lon, opt.min_lon,
        opt.obj_save_path, opt.osm_save_path, opt.mtl_file, opt.png_file,
        opt.addonpath, opt.asset_save_path, opt.export_path,
        opt.default_level_height, opt.default_building_level,
    )
