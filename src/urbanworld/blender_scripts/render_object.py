"""Blender script (auto-ported). Run via: blender -b -P <script> -- <args>"""
import sys, os
_pkg_path = os.environ.get("URBANWORLD_PKG_PATH", "")
if _pkg_path and _pkg_path not in sys.path:
    sys.path.insert(0, _pkg_path)


# conda activate blender
# $blender_path -b -P render_object.py

import bpy
import bmesh
import os
import sys
import mathutils
from mathutils import Vector, Matrix
import math
import argparse
import shutil

def clear_scene():
    """清空场景中的所有对象"""
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete(use_global=False)
    
    # 清理未使用的材质和纹理（保留导入的材质）
    # 注意：不要清理所有材质，因为这会删除导入的纹理

def create_material_with_texture(obj_name, texture_path):
    """为对象创建材质并应用纹理"""
    material = bpy.data.materials.new(name=f"Material_{obj_name}")
    material.use_nodes = True
    
    # 获取节点
    nodes = material.node_tree.nodes
    links = material.node_tree.links
    
    # 清除默认节点
    nodes.clear()
    
    # 添加输出节点
    output_node = nodes.new('ShaderNodeOutputMaterial')
    output_node.location = (600, 0)
    
    # 添加Principled BSDF节点
    bsdf_node = nodes.new('ShaderNodeBsdfPrincipled')
    bsdf_node.location = (400, 0)
    
    # 添加纹理图像节点
    tex_image = nodes.new('ShaderNodeTexImage')
    tex_image.location = (0, 0)
    
    # 加载纹理图像
    if os.path.exists(texture_path):
        tex_image.image = bpy.data.images.load(texture_path)
        print(f"  ✅ 纹理加载成功: {texture_path}")
    else:
        print(f"  ❌ 纹理文件不存在: {texture_path}")
        return material
    
    # 添加色调饱和度节点（增强颜色）
    hue_saturation = nodes.new('ShaderNodeHueSaturation')
    hue_saturation.location = (200, 100)
    hue_saturation.inputs['Saturation'].default_value = 1.3
    
    # 添加亮度对比度节点
    bright_contrast = nodes.new('ShaderNodeBrightContrast')
    bright_contrast.location = (200, -100)
    bright_contrast.inputs['Bright'].default_value = 0.1
    bright_contrast.inputs['Contrast'].default_value = 0.3
    
    # 连接节点
    links.new(tex_image.outputs['Color'], hue_saturation.inputs['Color'])
    links.new(hue_saturation.outputs['Color'], bright_contrast.inputs['Color'])
    links.new(bright_contrast.outputs['Color'], bsdf_node.inputs['Base Color'])
    links.new(bsdf_node.outputs['BSDF'], output_node.inputs['Surface'])
    
    return material

def import_3d_file(file_path):
    """导入3D文件（支持OBJ和GLB格式）并返回导入的对象"""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"3D文件不存在: {file_path}")
    
    # 记录导入前的对象
    objects_before = set(bpy.context.scene.objects)
    
    # 根据文件扩展名选择导入方法
    file_ext = os.path.splitext(file_path)[1].lower()
    
    try:
        if file_ext == '.obj':
            # 导入OBJ时尝试导入MTL文件
            bpy.ops.import_scene.obj(filepath=file_path, use_smooth_groups=True, use_split_objects=True)
        elif file_ext == '.glb' or file_ext == '.gltf':
            bpy.ops.import_scene.gltf(filepath=file_path)
        else:
            raise ValueError(f"不支持的文件格式: {file_ext}")
    except Exception as e:
        raise RuntimeError(f"导入文件失败: {e}")
    
    # 获取新导入的对象
    objects_after = set(bpy.context.scene.objects)
    new_objects = list(objects_after - objects_before)
    
    if not new_objects:
        raise RuntimeError("未能导入任何对象")
    
    return new_objects

def apply_texture_to_obj(obj, base_dir, obj_name):
    """为OBJ对象应用纹理（参考osm_get_pos的实现）"""
    
    # 查找可能的纹理文件路径
    possible_texture_paths = [
        os.path.join(base_dir, "output/refine/UV_inpaint_res_0.png"),
        os.path.join(base_dir, "output/UV_inpaint_res_0.png"),
        os.path.join(base_dir, "UV_inpaint_res_0.png"),
        os.path.join(base_dir, "texture.png"),
        os.path.join(base_dir, "diffuse.png"),
        os.path.join(base_dir, f"{obj_name}.png")
    ]
    
    texture_path = None
    for path in possible_texture_paths:
        if os.path.exists(path):
            texture_path = path
            break
    
    if texture_path:
        print(f"  🎨 找到纹理文件: {texture_path}")
        
        # 创建材质并应用纹理
        material = create_material_with_texture(obj_name, texture_path)
        
        # 应用材质到对象
        if obj.data.materials:
            obj.data.materials[0] = material
        else:
            obj.data.materials.append(material)
            
        return True
    else:
        print(f"  ❌ 未找到纹理文件，使用默认材质")
        return False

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
    """设置更好的照明系统"""
    # 清除现有光源
    bpy.ops.object.select_all(action='DESELECT')
    for obj in bpy.context.scene.objects:
        if obj.type == 'LIGHT':
            obj.select_set(True)
    bpy.ops.object.delete()
    
    # 1. 主光源 - 更强的能量
    bpy.ops.object.light_add(type='SUN', location=(5, 5, 10))
    main_light = bpy.context.active_object
    main_light.data.energy = 5.0  # 增强主光源
    main_light.data.angle = math.radians(10)  # 稍微软化阴影
    main_light.name = "Main_Light"
    
    # 2. 补光 - 专门照亮侧面
    bpy.ops.object.light_add(type='SUN', location=(-3, -3, 8))
    fill_light = bpy.context.active_object
    fill_light.data.energy = 3.0  # 增强补光
    fill_light.data.angle = math.radians(15)
    fill_light.name = "Fill_Light"
    
    # 3. 侧面光源 - 新增专门照亮侧面
    bpy.ops.object.light_add(type='SUN', location=(8, 0, 6))
    side_light = bpy.context.active_object
    side_light.data.energy = 2.5
    side_light.data.angle = math.radians(20)
    side_light.name = "Side_Light"
    
    # 4. 背景光 - 增强能量
    bpy.ops.object.light_add(type='SUN', location=(0, -8, 5))
    back_light = bpy.context.active_object
    back_light.data.energy = 2.0  # 增强背景光
    back_light.data.angle = math.radians(25)
    back_light.name = "Back_Light"
    
    # 5. 添加环境光照
    world = bpy.context.scene.world
    if world is None:
        world = bpy.data.worlds.new("World")
        bpy.context.scene.world = world
    
    world.use_nodes = True
    nodes = world.node_tree.nodes
    links = world.node_tree.links
    
    # 清除现有节点
    nodes.clear()
    
    # 添加环境纹理节点
    env_tex = nodes.new('ShaderNodeTexEnvironment')
    env_tex.location = (-300, 0)
    
    # 添加背景着色器
    bg_shader = nodes.new('ShaderNodeBackground')
    bg_shader.location = (0, 0)
    bg_shader.inputs['Strength'].default_value = 0.3  # 环境光强度
    bg_shader.inputs['Color'].default_value = (0.9, 0.95, 1.0, 1.0)  # 稍微偏蓝的环境色
    
    # 添加输出节点
    output = nodes.new('ShaderNodeOutputWorld')
    output.location = (300, 0)
    
    # 连接节点
    links.new(bg_shader.outputs['Background'], output.inputs['Surface'])
    
    print("  ✅ 增强照明系统设置完成")

def setup_camera_and_render_settings(resolution=1024):
    """设置相机和渲染参数"""
    # 添加相机
    bpy.ops.object.camera_add()
    camera = bpy.context.active_object
    camera.name = "RenderCamera"
    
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
        'diagonal': {
            'location': Vector((center.x + distance*0.7, center.y - distance*0.7, center.z + distance*0.5)),
            'rotation': (math.radians(60), 0, math.radians(45))
        }
    }
    
    config = view_configs[view_type]
    camera.location = config['location']
    camera.rotation_euler = config['rotation']
    
    # 让相机看向物体中心
    direction = center - camera.location
    rot_quat = direction.to_track_quat('-Z', 'Y')
    camera.rotation_euler = rot_quat.to_euler()

def enhance_materials_for_objects(objects, base_dir, obj_name):
    """增强对象的材质以便更好地显示（保持原有纹理或应用新纹理）"""
    for obj in objects:
        if obj.type == 'MESH':
            # 首先尝试应用纹理
            has_texture = apply_texture_to_obj(obj, base_dir, obj_name)
            
            if not has_texture:
                # 如果没有纹理，检查是否有现有材质
                if not obj.data.materials:
                    # 创建默认材质
                    material = bpy.data.materials.new(name=f"Material_{obj.name}")
                    material.use_nodes = True
                    
                    # 获取材质节点
                    nodes = material.node_tree.nodes
                    bsdf_node = nodes.get('Principled BSDF')
                    
                    if bsdf_node:
                        # 设置默认材质属性
                        bsdf_node.inputs['Base Color'].default_value = (0.8, 0.8, 0.8, 1.0)
                        bsdf_node.inputs['Metallic'].default_value = 0.1
                        bsdf_node.inputs['Roughness'].default_value = 0.4
                    
                    obj.data.materials.append(material)
                
                else:
                    # 增强现有材质
                    for mat_slot in obj.material_slots:
                        if mat_slot.material:
                            mat = mat_slot.material
                            if not mat.use_nodes:
                                mat.use_nodes = True
                            
                            nodes = mat.node_tree.nodes
                            bsdf_node = nodes.get('Principled BSDF')
                            
                            if bsdf_node:
                                if not bsdf_node.inputs['Base Color'].is_linked:
                                    current_color = bsdf_node.inputs['Base Color'].default_value
                                    if current_color == (0.8, 0.8, 0.8, 1.0):
                                        bsdf_node.inputs['Base Color'].default_value = (0.7, 0.7, 0.7, 1.0)
                                
                                if not bsdf_node.inputs['Metallic'].is_linked:
                                    bsdf_node.inputs['Metallic'].default_value = 0.1
                                if not bsdf_node.inputs['Roughness'].is_linked:
                                    bsdf_node.inputs['Roughness'].default_value = 0.4

def render_multiview_images(file_path, output_dir, output_png="preview.png", resolution=1024):
    """渲染多视图图像（支持OBJ和GLB格式，正确加载纹理）"""
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # print("清空场景...")
    clear_scene()
    
    # print(f"导入3D文件: {file_path}")
    imported_objects = import_3d_file(file_path)
    
    # print("计算对象边界...")
    center, size = calculate_object_bounds(imported_objects)
    # print(f"对象中心: {center}, 尺寸: {size}")
    
    # print("设置照明...")
    setup_lighting()
    
    # 获取文件信息用于纹理查找
    base_dir = os.path.dirname(file_path)
    obj_name = os.path.splitext(os.path.basename(file_path))[0]
    
    # print("处理材质和纹理...")
    enhance_materials_for_objects(imported_objects, base_dir, obj_name)
    
    # print("设置相机和渲染参数...")
    camera = setup_camera_and_render_settings(resolution)
    bpy.context.scene.camera = camera
    
    # 渲染45度视图
    view_type = 'diagonal'
    view_name = '45度视图'
    
    # print(f"渲染{view_name}...")
    
    # 定位相机
    position_camera_for_view(camera, center, size, view_type)
    
    # 设置输出路径
    output_path = os.path.join(output_dir, output_png)
    bpy.context.scene.render.filepath = output_path
    
    # 渲染
    bpy.ops.render.render(write_still=True)
    
    rendered_files = []
    if os.path.exists(output_path):
        rendered_files.append(output_path)
        print(f"  ✅ {view_name}渲染完成: {output_path}")
    else:
        print(f"  ❌ {view_name}渲染失败")
    
    return rendered_files

def main():
    """主函数"""
    print("=" * 60)
    print("Blender 多视图渲染器启动（支持OBJ和GLB格式，正确加载纹理）")
    print("=" * 60)

    parser = argparse.ArgumentParser(description='Evaluate the plausibility of generated building images in subdirectories.')
    parser.add_argument('--obj_save_path', type=str, required=True, help='Path to the root directory containing object subdirectories.')
    
    argv = sys.argv[sys.argv.index("--") + 1:]
    args = parser.parse_args(argv)

    data_dir = args.obj_save_path

    for dir_name in os.listdir(data_dir):
        dir_path = os.path.join(data_dir, dir_name)
        if os.path.isdir(dir_path):
            mesh_dir_name = "gen_mesh_plus"
            if os.path.exists(os.path.join(dir_path, "gen_mesh_reflected")):
                mesh_dir_name = "gen_mesh_reflected"
            elif os.path.exists(os.path.join(dir_path, "gen_mesh_plus")):
                mesh_dir_name = "gen_mesh_plus"
            else:
                print(f"No mesh directory found in {dir_path}, skip this directory")
                continue

            target_dir = os.path.join(dir_path, mesh_dir_name)
            targe_file = os.path.join(target_dir, f"{dir_name}_textured.glb")    
            # assert os.path.exists(targe_file), f"文件不存在: {targe_file}"
            if not os.path.exists(targe_file):
                print(f"文件不存在, 跳过: {targe_file}")
                continue

            object_file = targe_file
            output_dir = os.path.join(dir_path, "gen_object_preview")
            output_png_name = f"{dir_name}_preview.png"

            # print(os.path.join(output_dir, output_png_name))
            if os.path.exists(output_dir):
                # Clear existing directory
                shutil.rmtree(output_dir)
                print(f"清理已存在的输出目录: {output_dir}")
                os.makedirs(output_dir, exist_ok=True)
            else:
                os.makedirs(output_dir, exist_ok=True)

                

            try:
                rendered_files = render_multiview_images(
                    file_path=object_file,
                    output_dir=output_dir,
                    output_png=output_png_name,
                    resolution=1024
                )
            except Exception as e:
                print(f"渲染失败 {object_file}: {e}")
                import traceback
                traceback.print_exc()

    
    print("所有渲染任务完成！")

if __name__ == '__main__':
    main()