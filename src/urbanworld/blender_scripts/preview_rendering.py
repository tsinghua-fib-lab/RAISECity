"""Blender script (auto-ported). Run via: blender -b -P <script> -- <args>"""
import sys, os
_pkg_path = os.environ.get("URBANWORLD_PKG_PATH", "")
if _pkg_path and _pkg_path not in sys.path:
    sys.path.insert(0, _pkg_path)


# conda activate blender


import bpy
import bmesh
import os
import sys
import argparse
import mathutils
from mathutils import Vector, Matrix
import math

def clear_scene():
    """清空场景中的所有对象"""
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete(use_global=False)
    
    # 清理材质和纹理
    for material in bpy.data.materials:
        bpy.data.materials.remove(material)
    for texture in bpy.data.textures:
        bpy.data.textures.remove(texture)
    for image in bpy.data.images:
        bpy.data.images.remove(image)

def import_obj_file(obj_path):
    """导入OBJ文件并返回导入的对象"""
    if not os.path.exists(obj_path):
        raise FileNotFoundError(f"OBJ文件不存在: {obj_path}")
    
    # 记录导入前的对象
    objects_before = set(bpy.context.scene.objects)
    
    # 导入OBJ文件
    bpy.ops.import_scene.obj(filepath=obj_path)
    
    # 获取新导入的对象
    objects_after = set(bpy.context.scene.objects)
    new_objects = list(objects_after - objects_before)
    
    if not new_objects:
        raise RuntimeError("未能导入任何对象")
    
    return new_objects

def calculate_object_bounds(objects):
    """计算所有对象的边界框"""
    if not objects:
        return Vector((0, 0, 0)), Vector((1, 1, 1))
    
    # 初始化边界值
    min_coords = Vector((float('inf'), float('inf'), float('inf')))
    max_coords = Vector((float('-inf'), float('-inf'), float('-inf')))
    
    for obj in objects:
        if obj.type == 'MESH':
            # 获取对象的世界坐标边界框
            bbox_corners = [obj.matrix_world @ Vector(corner) for corner in obj.bound_box]
            
            for corner in bbox_corners:
                min_coords.x = min(min_coords.x, corner.x)
                min_coords.y = min(min_coords.y, corner.y)
                min_coords.z = min(min_coords.z, corner.z)
                max_coords.x = max(max_coords.x, corner.x)
                max_coords.y = max(max_coords.y, corner.y)
                max_coords.z = max(max_coords.z, corner.z)
    
    # 计算中心点和尺寸
    center = (min_coords + max_coords) / 2
    size = max_coords - min_coords
    
    return center, size

def setup_lighting():
    """设置三点式照明"""
    # 主光源
    bpy.ops.object.light_add(type='SUN', location=(5, 5, 10))
    main_light = bpy.context.active_object
    main_light.data.energy = 3.0
    main_light.name = "Main_Light"
    
    # 补光
    bpy.ops.object.light_add(type='SUN', location=(-5, -5, 8))
    fill_light = bpy.context.active_object
    fill_light.data.energy = 1.5
    fill_light.name = "Fill_Light"
    
    # 背景光
    bpy.ops.object.light_add(type='SUN', location=(0, -10, 5))
    back_light = bpy.context.active_object
    back_light.data.energy = 1.0
    back_light.name = "Back_Light"

def setup_camera_and_render_settings(resolution=1024, max_dimension=100):
    """设置相机和渲染参数
    
    Args:
        resolution: 渲染分辨率
        max_dimension: 场景最大尺寸，用于动态设置相机裁剪距离
    """
    # 添加相机
    bpy.ops.object.camera_add()
    camera = bpy.context.active_object
    camera.name = "RenderCamera"
    
    # 根据场景尺寸动态设置相机裁剪距离
    # 近裁剪面：取较小值但不低于0.0001（避免浮点精度问题）
    # 远裁剪面：取较大值，确保整个场景都能被渲染
    camera.data.clip_start = max(0.0001, min(0.001, max_dimension * 0.001))
    camera.data.clip_end = max(1000, max_dimension * 10)
    
    # 设置渲染引擎
    bpy.context.scene.render.engine = 'CYCLES'
    bpy.context.scene.cycles.samples = 128
    bpy.context.scene.cycles.use_denoising = True
    
    # 设置渲染分辨率
    bpy.context.scene.render.resolution_x = resolution
    bpy.context.scene.render.resolution_y = resolution
    bpy.context.scene.render.image_settings.file_format = 'PNG'
    bpy.context.scene.render.image_settings.color_mode = 'RGBA'
    
    # 设置背景为透明
    bpy.context.scene.render.film_transparent = True
    
    return camera

def position_camera_for_view(camera, center, size, view_type, distance_factor=2.5):
    """根据视图类型定位相机"""
    max_dimension = max(size.x, size.y, size.z)
    distance = max_dimension * distance_factor
    
    # 定义不同视图的相机位置和旋转
    view_configs = {
        'front': {
            'location': Vector((center.x, center.y - distance, center.z)),
            'rotation': (math.radians(90), 0, 0)
        },
        'top': {
            'location': Vector((center.x, center.y, center.z + distance)),
            'rotation': (0, 0, 0)
        },
        'side': {
            'location': Vector((center.x + distance, center.y, center.z)),
            'rotation': (math.radians(90), 0, math.radians(90))
        },
        'diagonal': {
            'location': Vector((center.x + distance*0.7, center.y - distance*0.7, center.z + distance*0.5)),
            'rotation': (math.radians(60), 0, math.radians(45))
        }
    }
    
    if view_type not in view_configs:
        raise ValueError(f"不支持的视图类型: {view_type}")
    
    config = view_configs[view_type]
    camera.location = config['location']
    camera.rotation_euler = config['rotation']
    
    # 让相机看向物体中心
    direction = center - camera.location
    rot_quat = direction.to_track_quat('-Z', 'Y')
    camera.rotation_euler = rot_quat.to_euler()

def create_material_for_objects(objects):
    """为对象创建材质以便更好地显示3D特征"""
    # 创建一个具有良好3D效果的材质
    material = bpy.data.materials.new(name="MultiView_Material")
    material.use_nodes = True
    
    # 获取材质节点
    nodes = material.node_tree.nodes
    links = material.node_tree.links
    
    # 清除默认节点
    nodes.clear()
    
    # 添加输出节点
    output_node = nodes.new(type='ShaderNodeOutputMaterial')
    output_node.location = (400, 0)
    
    # 添加原理化BSDF节点（修复节点类型）
    bsdf_node = nodes.new(type='ShaderNodeBsdfPrincipled')
    bsdf_node.location = (200, 0)
    
    # 设置材质属性以突出3D特征
    bsdf_node.inputs['Base Color'].default_value = (0.8, 0.8, 0.8, 1.0)  # 浅灰色
    bsdf_node.inputs['Metallic'].default_value = 0.1
    bsdf_node.inputs['Roughness'].default_value = 0.3
    
    # 连接节点
    links.new(bsdf_node.outputs['BSDF'], output_node.inputs['Surface'])
    
    # 为所有网格对象应用材质
    for obj in objects:
        if obj.type == 'MESH':
            if obj.data.materials:
                obj.data.materials[0] = material
            else:
                obj.data.materials.append(material)

def render_multiview_images(obj_path, output_dir, resolution=1024):
    """渲染四个视图的图像"""
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    print("清空场景...")
    clear_scene()
    
    print(f"导入OBJ文件: {obj_path}")
    imported_objects = import_obj_file(obj_path)
    
    print("计算对象边界...")
    center, size = calculate_object_bounds(imported_objects)
    print(f"对象中心: {center}, 尺寸: {size}")
    
    print("设置照明...")
    setup_lighting()
    
    print("创建材质...")
    create_material_for_objects(imported_objects)
    
    # 计算场景最大尺寸，用于设置相机裁剪距离
    max_dimension = max(size.x, size.y, size.z)
    print(f"场景最大尺寸: {max_dimension}")
    
    print("设置相机和渲染参数...")
    camera = setup_camera_and_render_settings(resolution, max_dimension)
    bpy.context.scene.camera = camera
    
    # 定义要渲染的视图
    views = [
        # ('front', '正视图'),
        # ('top', '俯视图'), 
        # ('side', '侧视图'),
        ('diagonal', '45度视图')
    ]
    
    rendered_files = []
    
    for view_type, view_name in views:
        print(f"渲染{view_name}...")
        
        # 定位相机
        position_camera_for_view(camera, center, size, view_type)
        
        # 设置输出路径
        output_path = os.path.join(output_dir, f"{view_type}_view.png")
        bpy.context.scene.render.filepath = output_path
        
        # 渲染
        bpy.ops.render.render(write_still=True)
        
        if os.path.exists(output_path):
            rendered_files.append(output_path)
            print(f"  ✅ {view_name}渲染完成: {output_path}")
        else:
            print(f"  ❌ {view_name}渲染失败")
    
    print(f"\n多视图渲染完成！共生成 {len(rendered_files)} 张图片")
    print("生成的图片:")
    for file_path in rendered_files:
        print(f"  {file_path}")
    
    return rendered_files

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='Blender多视图渲染器')
    parser.add_argument('--obj_save_path', type=str, required=True, help='OBJ文件路径')
    parser.add_argument('--resolution', type=int, default=1024, help='渲染分辨率 (默认: 1024)')
    
    # 解析命令行参数
    if "--" in sys.argv:
        argv = sys.argv[sys.argv.index("--") + 1:]
    else:
        argv = sys.argv[1:]
    
    args = parser.parse_args(argv)
    
    print("=" * 60)
    print("Blender 多视图渲染器启动")
    print("=" * 60)


    for dir_name in os.listdir(args.obj_save_path):
        dir_path = os.path.join(args.obj_save_path, dir_name)
        if os.path.isdir(dir_path):
            obj_file = os.path.join(dir_path, "mesh.obj")
            updated_obj_file = os.path.join(dir_path, "updated_data", "mesh.obj")
            if os.path.exists(updated_obj_file):
                obj_file = updated_obj_file
            if os.path.exists(obj_file):
                print(f"\n处理目录: {dir_path}")
                print(f"使用OBJ文件: {obj_file}")
                output_dir = os.path.join(dir_path, "three_view_images")
                try:
                    rendered_files = render_multiview_images(
                        obj_path=obj_file,
                        output_dir=output_dir,
                        resolution=args.resolution
                    )
                    
                    print("=" * 60)
                    print("渲染任务完成！")
                    print(f"共生成 {len(rendered_files)} 张图片")
                    print("=" * 60)
                    
                except Exception as e:
                    print(f"渲染失败: {e}")
                    import traceback
                    traceback.print_exc()
            else:
                print(f"未找到OBJ文件: {obj_file}")


if __name__ == '__main__':
    main()