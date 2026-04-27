"""Blender script (auto-ported). Run via: blender -b -P <script> -- <args>"""
import sys, os
_pkg_path = os.environ.get("URBANWORLD_PKG_PATH", "")
if _pkg_path and _pkg_path not in sys.path:
    sys.path.insert(0, _pkg_path)


import bpy
import math
import os
from typing import cast, Optional
import argparse
import sys
import bmesh
from mathutils import Vector



def remove_outlier_meshes(
    min_component_size: int = 10,  # 降低最小组件大小阈值
    size_ratio_threshold: float = 0.001,  # 降低大小比例阈值
    distance_threshold: float = None,
    max_distance_multiplier: float = 2.0  # 新增：最大距离倍数
):
    """
    检测并移除离群的小网格组件
    
    Args:
        min_component_size: 最小组件顶点数阈值（真正的噪声通常很小）
        size_ratio_threshold: 组件大小相对于最大组件的比例阈值
        distance_threshold: 距离阈值，如果为None则自动计算
        max_distance_multiplier: 最大距离倍数，超过这个倍数的组件才被认为是离群点
    """
    print("Detecting and removing outlier mesh components...")
    
    # 获取所有网格对象
    mesh_objects = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
    if not mesh_objects:
        print("No mesh objects found")
        return
    
    objects_to_remove = []
    
    for obj in mesh_objects:
        print(f"Analyzing object: {obj.name}")
        
        # 进入编辑模式
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.select_all(action='DESELECT')
        obj.select_set(True)
        bpy.ops.object.mode_set(mode='EDIT')
        
        # 创建bmesh实例
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        bm.verts.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        
        # 如果网格为空，跳过
        if len(bm.verts) == 0:
            bm.free()
            bpy.ops.object.mode_set(mode='OBJECT')
            continue
        
        # 分离不相连的组件
        components = []
        visited = set()
        
        def flood_fill(start_vert, component):
            """广度优先搜索找到连通组件"""
            stack = [start_vert]
            while stack:
                vert = stack.pop()
                if vert.index in visited:
                    continue
                visited.add(vert.index)
                component.append(vert)
                
                # 添加相邻顶点
                for edge in vert.link_edges:
                    other_vert = edge.other_vert(vert)
                    if other_vert.index not in visited:
                        stack.append(other_vert)
        
        # 找到所有连通组件
        for vert in bm.verts:
            if vert.index not in visited:
                component = []
                flood_fill(vert, component)
                if component:
                    components.append(component)
        
        print(f"Found {len(components)} connected components")
        
        if len(components) <= 1:
            bm.to_mesh(obj.data)
            obj.data.update()
            bm.free()
            bpy.ops.object.mode_set(mode='OBJECT')
            continue
        
        # 按组件大小排序（从大到小）
        components.sort(key=len, reverse=True)
        
        # 分析组件大小分布
        component_sizes = [len(comp) for comp in components]
        largest_size = component_sizes[0]
        
        # 计算统计信息
        total_vertices = sum(component_sizes)
        avg_size = total_vertices / len(components)
        median_size = sorted(component_sizes)[len(component_sizes) // 2]
        
        print(f"Component size statistics:")
        print(f"  Largest: {largest_size}, Average: {avg_size:.1f}, Median: {median_size}")
        print(f"  Top 10 sizes: {component_sizes[:10]}")
        
        # 计算每个组件的边界框和中心
        component_info = []
        for i, component in enumerate(components):
            if not component:
                continue
            
            coords = [obj.matrix_world @ vert.co for vert in component]
            xs = [co.x for co in coords]
            ys = [co.y for co in coords]
            zs = [co.z for co in coords]
            
            center = Vector((sum(xs)/len(xs), sum(ys)/len(ys), sum(zs)/len(zs)))
            size = len(component)
            
            # 计算边界框体积作为额外的大小指标
            bbox_volume = (max(xs) - min(xs)) * (max(ys) - min(ys)) * (max(zs) - min(zs))
            
            component_info.append({
                'index': i,
                'component': component,
                'center': center,
                'size': size,
                'bbox_volume': bbox_volume
            })
        
        # 计算所有组件的中心点，用于判断主要建筑区域
        all_centers = [info['center'] for info in component_info]
        
        # 使用前几个最大组件的中心作为主要区域中心
        main_components_count = min(10, len(component_info))  # 考虑前10个最大组件
        main_centers = [info['center'] for info in component_info[:main_components_count]]
        
        if main_centers:
            # 计算主要区域的中心
            main_region_center = Vector((
                sum(c.x for c in main_centers) / len(main_centers),
                sum(c.y for c in main_centers) / len(main_centers),
                sum(c.z for c in main_centers) / len(main_centers)
            ))
            
            # 计算主要区域的典型距离
            distances_to_main = [(c - main_region_center).length for c in main_centers]
            typical_distance = sum(distances_to_main) / len(distances_to_main) if distances_to_main else 1.0
            
            # 自动计算距离阈值
            if distance_threshold is None:
                auto_distance_threshold = typical_distance * max_distance_multiplier
            else:
                auto_distance_threshold = distance_threshold
        else:
            main_region_center = Vector((0, 0, 0))
            auto_distance_threshold = 10.0  # 默认值
        
        print(f"Main region center: {main_region_center}")
        print(f"Typical distance: {typical_distance:.3f}")
        print(f"Using distance threshold: {auto_distance_threshold:.3f}")
        
        # 标记要删除的顶点 - 使用更严格的条件
        verts_to_delete = []
        components_removed = 0
        
        for info in component_info:
            component = info['component']
            component_size = info['size']
            center = info['center']
            bbox_volume = info['bbox_volume']
            
            # 计算与主要区域的距离
            distance_to_main = (center - main_region_center).length
            
            # 更严格的离群点判断条件
            is_too_small = component_size < min_component_size
            is_too_thin = bbox_volume < 0.001  # 非常薄的片状结构
            is_too_far = distance_to_main > auto_distance_threshold
            is_very_small_ratio = (component_size / largest_size) < size_ratio_threshold
            
            # 只有同时满足多个条件才删除
            should_remove = (is_too_small and (is_too_thin or is_very_small_ratio)) or \
                           (is_too_far and is_too_small)
            
            if should_remove:
                print(f"Component {info['index']}: {component_size} verts, "
                      f"distance: {distance_to_main:.3f}, volume: {bbox_volume:.6f}")
                print(f"  -> Marking for removal (small: {is_too_small}, "
                      f"thin: {is_too_thin}, far: {is_too_far}, tiny_ratio: {is_very_small_ratio})")
                # raise NotImplementedError
                verts_to_delete.extend(component)
                components_removed += 1
        
        # 删除标记的顶点
        if verts_to_delete:
            print(f"Removing {len(verts_to_delete)} outlier vertices from {components_removed} components")
            
            # 确保顶点仍然有效
            valid_verts_to_delete = [v for v in verts_to_delete if v.is_valid]
            
            if valid_verts_to_delete:
                try:
                    bmesh.ops.delete(bm, geom=valid_verts_to_delete, context='VERTS')
                    print(f"Successfully removed {len(valid_verts_to_delete)} vertices")
                except Exception as e:
                    print(f"Error during vertex deletion: {e}")
            else:
                print("No valid vertices to delete")
        else:
            print("No outlier vertices found to remove")
        
        # 更新网格
        try:
            bm.to_mesh(obj.data)
            obj.data.update()
            print(f"Updated mesh. Remaining vertices: {len(obj.data.vertices)}")
        except Exception as e:
            print(f"Error updating mesh: {e}")
        
        bm.free()
        bpy.ops.object.mode_set(mode='OBJECT')
        
        # 如果对象变空了，标记删除
        if len(obj.data.vertices) == 0:
            objects_to_remove.append(obj)
    
    # 删除空对象
    for obj in objects_to_remove:
        print(f"Removing empty object: {obj.name}")
        bpy.data.objects.remove(obj, do_unlink=True)
    
    print(f"Outlier removal completed. Removed {len(objects_to_remove)} empty objects.")

def analyze_mesh_quality():
    """分析网格质量，提供统计信息"""
    print("\n=== Mesh Quality Analysis ===")
    
    mesh_objects = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
    if not mesh_objects:
        print("No mesh objects found")
        return
    
    total_verts = 0
    total_faces = 0
    
    for obj in mesh_objects:
        vert_count = len(obj.data.vertices)
        face_count = len(obj.data.polygons)
        total_verts += vert_count
        total_faces += face_count
        
        # 计算边界框
        bbox_corners = [obj.matrix_world @ Vector(corner) for corner in obj.bound_box]
        xs = [co.x for co in bbox_corners]
        ys = [co.y for co in bbox_corners]
        zs = [co.z for co in bbox_corners]
        
        size = Vector((max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs)))
        
        print(f"Object '{obj.name}':")
        print(f"  Vertices: {vert_count}, Faces: {face_count}")
        print(f"  Bounding box size: {size.x:.3f} x {size.y:.3f} x {size.z:.3f}")
    
    print(f"\nTotal: {len(mesh_objects)} objects, {total_verts} vertices, {total_faces} faces")
    print("=== End Analysis ===\n")


def strip_bottom_plane(
    plane_height_threshold: float = 0.09,
    corner_threshold: float = 0.1,
    plane_height_padding: float = 0.0009,
):
    print("Stripping bottom plane in Blender...")
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    if not meshes:
        print("No meshes found, exporting unchanged")
        return

    verts_world = [o.matrix_world @ v.co for m in meshes for o in [m] for v in cast(bpy.types.Mesh, o.data).vertices]
    z_vals = [v.z for v in verts_world]
    z_min, z_max = min(z_vals), max(z_vals)
    height_total = z_max - z_min
    if height_total == 0:
        print("Zero-height mesh, exporting unchanged")
        return

    plane_height = z_min + plane_height_threshold * height_total
    print(f"Plane height: {plane_height}")

    verts_plane = [v for v in verts_world if v.z <= plane_height]
    if len(verts_plane) == 0:
        print("Insufficient potential plane verts, exporting unchanged")
        return
    print(f"Found {len(verts_plane)} potential plane verts")

    def bounds_xy(verts):
        xs: list[float] = [v.x for v in verts]
        ys: list[float] = [v.y for v in verts]
        return min(xs), max(xs), min(ys), max(ys)
    def bounds_xy_points(verts):
        x_min, x_max, y_min, y_max = bounds_xy(verts)
        return (x_min, y_min), (x_max, y_min), (x_max, y_max), (x_min, y_max)
    def bounds_diff(bounds1: tuple[tuple[float, float], tuple[float, float], tuple[float, float], tuple[float, float]], bounds2: tuple[tuple[float, float], tuple[float, float], tuple[float, float], tuple[float, float]]):
        return (
            (bounds1[0][0] - bounds2[0][0], bounds1[0][1] - bounds2[0][1]),
            (bounds1[1][0] - bounds2[1][0], bounds1[1][1] - bounds2[1][1]),
            (bounds1[2][0] - bounds2[2][0], bounds1[2][1] - bounds2[2][1]),
            (bounds1[3][0] - bounds2[3][0], bounds1[3][1] - bounds2[3][1]),
        )
    def bounds_diff_dist(bounds_diff: tuple[tuple[float, float], tuple[float, float], tuple[float, float], tuple[float, float]]):
        return (
            math.sqrt(bounds_diff[0][0] ** 2 + bounds_diff[0][1] ** 2),
            math.sqrt(bounds_diff[1][0] ** 2 + bounds_diff[1][1] ** 2),
            math.sqrt(bounds_diff[2][0] ** 2 + bounds_diff[2][1] ** 2),
            math.sqrt(bounds_diff[3][0] ** 2 + bounds_diff[3][1] ** 2),
        )

    world_bounds = bounds_xy_points(verts_world)
    plane_bounds = bounds_xy_points(verts_plane)
    print(f"World xy bounds: {world_bounds}")
    print(f"Plane xy bounds: {plane_bounds}")

    diff = bounds_diff(world_bounds, plane_bounds)
    diff_dist = bounds_diff_dist(diff)
    print(f"World-plane xy diff: {diff}")
    print(f"World-plane xy diff dist: {diff_dist}")

    corner_dist_sqrd = (corner_threshold * (world_bounds[2][0] - world_bounds[0][0])) ** 2 + (corner_threshold * (world_bounds[2][1] - world_bounds[0][1])) ** 2
    corner_dist = math.sqrt(corner_dist_sqrd)
    print(f"Corner dist: {corner_dist}")
    if diff_dist[0] > corner_dist or diff_dist[1] > corner_dist or diff_dist[2] > corner_dist or diff_dist[3] > corner_dist:
        print(f"Plane is too far from world bounds, exporting unchanged, corner dist: {corner_dist}")
        return
    
    # At this point, we have decided we have a plane - we now need to determine how tall to remove

    plane_height = 0.0
    for cx, cy, cz in verts_plane:
        if (world_bounds[0][0] - cx) ** 2 + (world_bounds[0][1] - cy) ** 2 <= corner_dist_sqrd:
            plane_height = max(plane_height, cz - z_min)
            continue
        if (world_bounds[1][0] - cx) ** 2 + (world_bounds[1][1] - cy) ** 2 <= corner_dist_sqrd:
            plane_height = max(plane_height, cz - z_min)
            continue
        if (world_bounds[2][0] - cx) ** 2 + (world_bounds[2][1] - cy) ** 2 <= corner_dist_sqrd:
            plane_height = max(plane_height, cz - z_min)
            continue
        if (world_bounds[3][0] - cx) ** 2 + (world_bounds[3][1] - cy) ** 2 <= corner_dist_sqrd:
            plane_height = max(plane_height, cz - z_min)
            continue

    if plane_height == 0.0:
        print("Plane height was 0")
        plane_height = 0.001 * (z_max - z_min)
    plane_height += plane_height_padding * (z_max - z_min)
    print("Creating ground plane cube with height", plane_height)

    center = (world_bounds[0][0] + world_bounds[1][0]) / 2, (world_bounds[0][1] + world_bounds[3][1]) / 2, z_min + plane_height / 2
    bpy.ops.mesh.primitive_cube_add(size=1, location=center)
    cube = bpy.context.active_object
    if cube is None:
        print("Invalid cube, exporting unchanged")
        return
    
    target_scale = ((world_bounds[1][0] - world_bounds[0][0]) + 1, (world_bounds[3][1] - world_bounds[0][1]) + 1, plane_height)
    cube.scale = target_scale
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    print("Cube created at", center, "with scale", cube.scale)

    all_objs_in_scene = bpy.data.objects
    for obj in all_objs_in_scene:
        if obj.type != "MESH":
            continue
        if obj == cube:
            print("Skipping ground plane cube")
            continue
        print("Processing object:", obj.name)
        bpy.context.view_layer.objects.active = obj
        mod = cast(bpy.types.BooleanModifier, obj.modifiers.new("strip_plane", "BOOLEAN"))
        mod.operation = "DIFFERENCE"
        mod.object = cube
        bpy.ops.object.modifier_apply(modifier=mod.name)

    bpy.data.objects.remove(cube, do_unlink=True)

def get_file_format(filepath: str) -> str:
    """获取文件格式"""
    return os.path.splitext(filepath)[1].lower()

def import_file(filepath: str) -> bool:
    """根据文件格式导入文件"""
    if not os.path.exists(filepath):
        print(f"Error: File does not exist: {filepath}")
        return False
    
    file_format = get_file_format(filepath)
    
    try:
        if file_format == '.obj':
            print(f"Importing OBJ file: {filepath}")
            bpy.ops.wm.obj_import(filepath=filepath)
        elif file_format == '.glb':
            print(f"Importing GLB file: {filepath}")
            bpy.ops.import_scene.gltf(filepath=filepath)
        elif file_format == '.gltf':
            print(f"Importing GLTF file: {filepath}")
            bpy.ops.import_scene.gltf(filepath=filepath)
        else:
            print(f"Error: Unsupported file format: {file_format}")
            return False
        
        print(f"Successfully imported: {filepath}")
        return True
        
    except Exception as e:
        print(f"Error importing file {filepath}: {e}")
        return False

def export_file(filepath: str, file_format: Optional[str] = None) -> bool:
    """导出文件到指定路径"""
    # 确保输出目录存在
    output_dir = os.path.dirname(filepath)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
    
    # 如果没有指定格式，从文件扩展名推断
    if file_format is None:
        file_format = get_file_format(filepath)
    
    try:
        if file_format == '.obj':
            print(f"Exporting to OBJ: {filepath}")
            bpy.ops.wm.obj_export(filepath=filepath)
        elif file_format == '.glb':
            print(f"Exporting to GLB: {filepath}")
            bpy.ops.export_scene.gltf(filepath=filepath, export_format='GLB')
        elif file_format == '.gltf':
            print(f"Exporting to GLTF: {filepath}")
            bpy.ops.export_scene.gltf(filepath=filepath, export_format='GLTF_SEPARATE')
        else:
            print(f"Error: Unsupported export format: {file_format}")
            return False
        
        print(f"Successfully exported to: {filepath}")
        return True
        
    except Exception as e:
        print(f"Error exporting to {filepath}: {e}")
        return False

def process_mesh(input_path: str, output_path: Optional[str] = None, 
                plane_height_threshold: float = 0.1,
                corner_threshold: float = 0.2,
                plane_height_padding: float = 0.001,
                # 离群点检测参数
                enable_outlier_removal: bool = True,
                min_component_size: int = 100,
                size_ratio_threshold: float = 0.05,
                distance_threshold: Optional[float] = None) -> bool:
    """
    处理网格文件：导入、分析、去除离群点、去除底部平面、导出
    
    Args:
        input_path: 输入文件路径 (支持 .obj, .glb, .gltf)
        output_path: 输出文件路径 (可选，如果不指定则使用输入路径添加后缀)
        plane_height_threshold: 平面高度阈值
        corner_threshold: 角落阈值
        plane_height_padding: 平面高度填充
        enable_outlier_removal: 是否启用离群点移除
        min_component_size: 最小组件顶点数阈值
        size_ratio_threshold: 组件大小相对于最大组件的比例阈值
        distance_threshold: 距离阈值，如果为None则自动计算
    
    Returns:
        bool: 处理是否成功
    """
    print(f"Starting mesh processing pipeline...")
    print(f"Input: {input_path}")
    
    # 重置Blender场景
    bpy.ops.wm.read_factory_settings(use_empty=True)
    
    # 导入文件
    if not import_file(input_path):
        return False
    
    # # 分析网格质量
    # analyze_mesh_quality()
    
    # # 去除离群点（如果启用）
    # if enable_outlier_removal:
    #     remove_outlier_meshes(min_component_size, size_ratio_threshold, distance_threshold)
    #     print("After outlier removal:")
    #     analyze_mesh_quality()

    # 处理网格
    strip_bottom_plane(plane_height_threshold, corner_threshold, plane_height_padding)
    
    # 确定输出路径
    if output_path is None:
        input_dir = os.path.dirname(input_path)
        input_name = os.path.splitext(os.path.basename(input_path))[0]
        input_ext = get_file_format(input_path)
        output_path = os.path.join(input_dir, f"{input_name}_processed{input_ext}")
    
    print(f"Output: {output_path}")
    
    # 导出文件
    return export_file(output_path)

# 主执行代码
if __name__ == "__main__":
    # 示例用法 - 可以处理不同格式的文件
    
    parser = argparse.ArgumentParser(description='Precisely extract street view images that can capture a building')
    parser.add_argument('--obj_save_path', type=str, required=True, help='OBJ文件路径')    
    parser.add_argument('--enable_outlier_removal', action='store_true', default=True, help='启用离群点移除')
    parser.add_argument('--min_component_size', type=int, default=100, help='最小组件顶点数阈值')
    parser.add_argument('--size_ratio_threshold', type=float, default=0.05, help='组件大小比例阈值')
    parser.add_argument('--distance_threshold', type=float, default=None, help='距离阈值')
        
    argv = sys.argv[sys.argv.index("--") + 1:]
    args = parser.parse_args(argv)

    data_dir = args.obj_save_path

    for dir_name in os.listdir(data_dir):
        dir_path = os.path.join(data_dir, dir_name)
        if os.path.isdir(dir_path):
            if not os.path.exists(os.path.join(dir_path, "meta_info.json")):
                print(f"✗ Meta info file not found, skipping: {dir_path}")
                continue

            mesh_dir_name = "gen_mesh_plus"
            if os.path.exists(os.path.join(dir_path, "gen_mesh_reflected")):
                mesh_dir_name = "gen_mesh_reflected"
            elif os.path.exists(os.path.join(dir_path, "gen_mesh_plus")):
                mesh_dir_name = "gen_mesh_plus"
            else:
                raise ValueError(f"No mesh directory found in {dir_path}")


            raw_mesh_file = os.path.join(dir_path, mesh_dir_name, f"{dir_name}_textured.glb")
            if os.path.exists(raw_mesh_file):
                if os.path.exists(os.path.join(dir_path, mesh_dir_name, f"{dir_name}_textured_processed.glb")):
                    print(f"✓ Processed file already exists, skipping: {raw_mesh_file}")
                    continue

                success = process_mesh(
                    raw_mesh_file,
                    enable_outlier_removal=args.enable_outlier_removal,
                    min_component_size=args.min_component_size,
                    size_ratio_threshold=args.size_ratio_threshold,
                    distance_threshold=args.distance_threshold
                )
                if success:
                    print(f"✓ Successfully processed: {raw_mesh_file}")
                else:
                    print(f"✗ Failed to process: {raw_mesh_file}")
            else:
                raise ValueError(f"Raw mesh file not found: {raw_mesh_file}")

    # # 处理GLB文件
    # input_file = "/data/shengyuan/UrbanWorld/new_thu_tiny2_obj/map.osm_buildings.001/gen_mesh/map.osm_buildings.001_textured.glb"
    
    # # 方式1: 自动生成输出路径（输入文件名_processed.glb）
    # success = process_mesh(input_file)
    
    # 方式2: 指定输出路径
    # output_file = "/data/shengyuan/UrbanWorld/output/processed_building.glb"
    # success = process_mesh(input_file, output_file)
    
    # 方式3: 转换格式（GLB输入，OBJ输出）
    # output_file = "/data/shengyuan/UrbanWorld/output/processed_building.obj"
    # success = process_mesh(input_file, output_file)
    
    # if success:
    #     print("Mesh processing completed successfully!")
    # else:
    #     print("Mesh processing failed!")