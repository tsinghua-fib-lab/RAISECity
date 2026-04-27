"""Blender script (auto-ported). Run via: blender -b -P <script> -- <args>"""
import sys, os
_pkg_path = os.environ.get("URBANWORLD_PKG_PATH", "")
if _pkg_path and _pkg_path not in sys.path:
    sys.path.insert(0, _pkg_path)


import bpy
import os
import sys
import argparse
import math
import numpy as np
from mathutils import Vector, Matrix
import json


def import_obj_safe(filepath, name_prefix):
    """安全导入OBJ文件 - 基于new_osm_get_pos的逻辑"""
    if not os.path.exists(filepath):
        print(f"警告: 文件不存在 {filepath}")
        return []
    
    objects_before = set(bpy.data.objects)
    try:
        bpy.ops.import_scene.obj(filepath=filepath)
    except Exception as e:
        print(f"错误: 无法导入 {filepath}, 错误: {e}")
        return []
    
    objects_after = set(bpy.data.objects)
    new_objects = list(objects_after - objects_before)
    
    # 筛选出MESH对象，排除Cube类对象
    mesh_objects = []
    cube_objects = []
    
    for obj in new_objects:
        if obj.type == 'MESH':
            if obj.name.startswith('Cube'):
                cube_objects.append(obj)
            else:
                mesh_objects.append(obj)
    
    # 删除Cube对象
    for cube_obj in cube_objects:
        bpy.data.objects.remove(cube_obj, do_unlink=True)
    
    # 重命名mesh对象
    for i, obj in enumerate(mesh_objects):
        obj.name = f"{name_prefix}_{i}" if len(mesh_objects) > 1 else name_prefix
    
    return mesh_objects

def import_gltf_safe(filepath, name_prefix):
    """安全导入GLTF文件"""
    if not os.path.exists(filepath):
        print(f"警告: 文件不存在 {filepath}")
        return []
    
    objects_before = set(bpy.data.objects)
    try:
        bpy.ops.import_scene.gltf(filepath=filepath)
    except Exception as e:
        print(f"错误: 无法导入 {filepath}, 错误: {e}")
        return []
    
    objects_after = set(bpy.data.objects)
    new_objects = list(objects_after - objects_before)
    
    # 筛选MESH对象
    mesh_objects = [obj for obj in new_objects if obj.type == 'MESH']
    
    # 重命名mesh对象
    for i, obj in enumerate(mesh_objects):
        obj.name = f"{name_prefix}_{i}" if len(mesh_objects) > 1 else name_prefix
    
    return mesh_objects

def import_model_safe(filepath, name_prefix):
    """根据文件扩展名安全导入模型"""
    _, ext = os.path.splitext(filepath.lower())
    
    if ext in ['.obj']:
        return import_obj_safe(filepath, name_prefix)
    elif ext in ['.gltf', '.glb']:
        return import_gltf_safe(filepath, name_prefix)
    else:
        print(f"警告: 不支持的文件格式 {ext}")
        return []

def get_object_dimensions(obj):
    """获取对象尺寸"""
    return obj.dimensions

def calculate_scale_using_dimensions(reference_obj, target_obj):
    # """基于对象尺寸乘积计算缩放因子"""
    ref_dims = reference_obj.dimensions
    target_dims = target_obj.dimensions

    # ref_bottom_area = ref_dims.x * ref_dims.y
    # target_bottom_area = target_dims.x * target_dims.y
    # if target_bottom_area > 0.0001:
    #     area_ratio = ref_bottom_area / target_bottom_area
    #     scale_factor = math.sqrt(area_ratio)
    # else:
    #     scale_factor = 1.0
    
    # 计算三维尺寸的乘积（体积近似）
    ref_volume = ref_dims.x * ref_dims.y * ref_dims.z
    target_volume = target_dims.x * target_dims.y * target_dims.z
    
    print(f"参考对象尺寸: {ref_dims.x:.2f} × {ref_dims.y:.2f} × {ref_dims.z:.2f} = {ref_volume:.2f}")
    print(f"目标对象尺寸: {target_dims.x:.2f} × {target_dims.y:.2f} × {target_dims.z:.2f} = {target_volume:.2f}")
    
    if target_volume > 0.0001:
        # 体积比的立方根得到线性缩放因子
        volume_ratio = ref_volume / target_volume
        scale_factor = volume_ratio ** (1/3)
    else:
        scale_factor = 1.0
    
    # # 合理性检查
    # # scale_factor = max(0.1, min(10.0, scale_factor))
    
    # print(f"体积比: {volume_ratio:.3f}, 缩放因子: {scale_factor:.3f}")
    
    return scale_factor    


def calculate_optimal_rotation_by_vectors_improved(reference_obj, target_obj):
    """改进的基于向量方法计算最优旋转角度 - 更好处理不规则底面"""
    print(f"=== 改进向量方法计算旋转角度 ===")
    
    # 先计算缩放因子
    scale_factor = calculate_scale_using_dimensions(reference_obj, target_obj)
    print(f"用于旋转计算的缩放因子: {scale_factor:.3f}")
    
    def get_object_bottom_vertices_improved(obj, scale=1.0):
        """改进的底面顶点获取 - 更好处理不规则形状"""
        vertices = []
        z_values = []
        
        # 收集所有顶点的Z值
        for vert in obj.data.vertices:
            world_coord = obj.matrix_world @ vert.co
            z_values.append(world_coord.z)
        
        if not z_values:
            return None
        
        # 使用更智能的底面检测
        z_values = np.array(z_values)
        min_z = np.min(z_values)
        
        # 动态调整容差，基于Z轴分布
        z_range = np.max(z_values) - min_z
        tolerance = max(0.01, z_range * 0.05)  # 5%的Z轴范围或最小0.01
        
        print(f"  Z值范围: {min_z:.3f} ~ {np.max(z_values):.3f}, 容差: {tolerance:.3f}")
        
        # 收集底面附近的所有顶点
        for vert in obj.data.vertices:
            world_coord = obj.matrix_world @ vert.co
            if abs(world_coord.z - min_z) <= tolerance:
                x = world_coord.x * scale
                y = world_coord.y * scale
                vertices.append((x, y))
        
        return np.array(vertices) if vertices else None
    
    def calculate_shape_features(vertices):
        """计算形状特征，适合不规则形状"""
        if vertices is None or len(vertices) < 3:
            return {}
        
        features = {}
        
        # 1. 计算中心点
        center = np.mean(vertices, axis=0)
        features['center'] = center
        
        # 2. 计算主成分分析
        centered_vertices = vertices - center
        if len(centered_vertices) >= 2:
            cov_matrix = np.cov(centered_vertices.T)
            eigenvalues, eigenvectors = np.linalg.eig(cov_matrix)
            
            # 按特征值排序
            sorted_indices = np.argsort(eigenvalues)[::-1]
            
            # 主方向向量
            principal_vector = eigenvectors[:, sorted_indices[0]]
            secondary_vector = eigenvectors[:, sorted_indices[1]]
            
            # 确保方向一致性
            if principal_vector[0] < 0:
                principal_vector *= -1
            if secondary_vector[0] < 0:
                secondary_vector *= -1
                
            features['principal_vector'] = principal_vector
            features['secondary_vector'] = secondary_vector
            features['eigenvalues'] = eigenvalues[sorted_indices]
        
        # 3. 计算凸包和最长边
        try:
            # 简单凸包算法（Graham扫描）
            def graham_scan(points):
                def cross_product(O, A, B):
                    return (A[0] - O[0]) * (B[1] - O[1]) - (A[1] - O[1]) * (B[0] - O[0])
                
                points = sorted(set(map(tuple, points)))
                if len(points) <= 1:
                    return points
                
                # 下凸包
                lower = []
                for p in points:
                    while len(lower) >= 2 and cross_product(lower[-2], lower[-1], p) <= 0:
                        lower.pop()
                    lower.append(p)
                
                # 上凸包
                upper = []
                for p in reversed(points):
                    while len(upper) >= 2 and cross_product(upper[-2], upper[-1], p) <= 0:
                        upper.pop()
                    upper.append(p)
                
                return np.array(lower[:-1] + upper[:-1])
            
            hull_vertices = graham_scan(vertices)
            features['hull_vertices'] = hull_vertices
            
            # 找到最长边
            if len(hull_vertices) >= 2:
                max_distance = 0
                longest_edge_vector = None
                
                for i in range(len(hull_vertices)):
                    for j in range(i + 1, len(hull_vertices)):
                        vector = hull_vertices[j] - hull_vertices[i]
                        distance = np.linalg.norm(vector)
                        
                        if distance > max_distance:
                            max_distance = distance
                            longest_edge_vector = vector / distance
                
                features['longest_edge_vector'] = longest_edge_vector
                features['max_edge_length'] = max_distance
        
        except Exception as e:
            print(f"  凸包计算失败: {e}")
        
        # 4. 计算形状的长宽比和方向性
        if 'eigenvalues' in features and len(features['eigenvalues']) >= 2:
            # 形状的长宽比（椭圆近似）
            ratio = features['eigenvalues'][0] / max(features['eigenvalues'][1], 1e-6)
            features['aspect_ratio'] = ratio
            features['shape_regularity'] = min(features['eigenvalues']) / max(features['eigenvalues'])
        
        # 5. 计算边界框特征
        min_coords = np.min(vertices, axis=0)
        max_coords = np.max(vertices, axis=0)
        bbox_size = max_coords - min_coords
        
        features['bbox_vector'] = np.array([1.0, 0.0]) if bbox_size[0] > bbox_size[1] else np.array([0.0, 1.0])
        features['bbox_aspect_ratio'] = max(bbox_size) / max(min(bbox_size), 1e-6)
        
        return features
    
    def calculate_feature_similarity(ref_features, target_features):
        """计算特征相似度"""
        similarities = {}
        
        # 1. 主方向相似度
        if 'principal_vector' in ref_features and 'principal_vector' in target_features:
            ref_vec = ref_features['principal_vector']
            target_vec = target_features['principal_vector']
            
            # 计算余弦相似度（考虑180度对称）
            dot_product = np.dot(ref_vec, target_vec)
            similarities['principal'] = max(abs(dot_product), abs(-dot_product))
        
        # 2. 最长边相似度
        if 'longest_edge_vector' in ref_features and 'longest_edge_vector' in target_features:
            ref_edge = ref_features['longest_edge_vector']
            target_edge = target_features['longest_edge_vector']
            
            dot_product = np.dot(ref_edge, target_edge)
            similarities['longest_edge'] = max(abs(dot_product), abs(-dot_product))
        
        # 3. 边界框相似度
        if 'bbox_vector' in ref_features and 'bbox_vector' in target_features:
            ref_bbox = ref_features['bbox_vector']
            target_bbox = target_features['bbox_vector']
            
            dot_product = np.dot(ref_bbox, target_bbox)
            similarities['bbox'] = max(abs(dot_product), abs(-dot_product))
        
        # 4. 形状规律性匹配度
        if 'aspect_ratio' in ref_features and 'aspect_ratio' in target_features:
            ref_ratio = ref_features['aspect_ratio']
            target_ratio = target_features['aspect_ratio']
            
            # 长宽比的相似度
            ratio_similarity = 1.0 / (1.0 + abs(np.log(ref_ratio / max(target_ratio, 1e-6))))
            similarities['aspect_ratio'] = ratio_similarity
        
        return similarities
    
    # 获取参考对象和目标对象的底面顶点
    ref_vertices = get_object_bottom_vertices_improved(reference_obj, scale=1.0)
    target_vertices = get_object_bottom_vertices_improved(target_obj, scale=scale_factor)
    
    if ref_vertices is None or target_vertices is None:
        print("警告: 无法获取底面顶点，使用默认角度")
        return 0.0
    
    print(f"参考对象底面顶点数: {len(ref_vertices)}")
    print(f"目标对象底面顶点数: {len(target_vertices)}")
    
    # 计算参考对象的特征
    ref_features = calculate_shape_features(ref_vertices)
    print("参考对象特征:")
    if 'aspect_ratio' in ref_features:
        print(f"  长宽比: {ref_features['aspect_ratio']:.3f}")
    if 'shape_regularity' in ref_features:
        print(f"  形状规律性: {ref_features['shape_regularity']:.3f}")
    if 'max_edge_length' in ref_features:
        print(f"  最长边长度: {ref_features['max_edge_length']:.3f}")
    
    # 测试四个候选角度
    test_angles = [0, np.pi/2, np.pi, 3*np.pi/2]  # 0°, 90°, 180°, 270°
    best_angle = 0.0
    max_score = -1.0
    
    print("开始不规则形状向量匹配分析...")
    
    for angle in test_angles:
        # 旋转目标顶点
        cos_a, sin_a = np.cos(angle), np.sin(angle)
        rotation_matrix = np.array([[cos_a, -sin_a], [sin_a, cos_a]])
        
        # 以参考中心为旋转中心
        ref_center = ref_features['center']
        target_center = np.mean(target_vertices, axis=0)
        
        # 将目标移动到参考中心，然后旋转
        centered_target = target_vertices - target_center + ref_center
        rotated_vertices = (centered_target - ref_center) @ rotation_matrix.T + ref_center
        
        # 计算旋转后的特征
        target_features = calculate_shape_features(rotated_vertices)
        
        # 计算特征相似度
        similarities = calculate_feature_similarity(ref_features, target_features)
        
        # 自适应权重：根据形状特性调整权重
        weights = {
            'principal': 0.4,
            'longest_edge': 0.3,
            'bbox': 0.2,
            'aspect_ratio': 0.1
        }
        
        # 如果形状很不规律，增加主成分分析的权重
        if 'shape_regularity' in ref_features and ref_features['shape_regularity'] < 0.5:
            weights['principal'] = 0.5
            weights['longest_edge'] = 0.35
            weights['bbox'] = 0.1
            weights['aspect_ratio'] = 0.05
        
        # 计算加权组合分数
        combined_score = sum(similarities.get(key, 0.0) * weight for key, weight in weights.items())
        
        angle_deg = np.degrees(angle)
        score_str = ", ".join([f"{k}={v:.3f}" for k, v in similarities.items()])
        print(f"  角度 {angle_deg:6.1f}°: {score_str}, 总分={combined_score:.3f}")
        
        if combined_score > max_score:
            max_score = combined_score
            best_angle = angle
    
    # 转换为实际应用的角度
    final_angle = -best_angle
    
    print(f"\n不规则形状向量方法最高得分: {max_score:.3f}")
    print(f"最佳角度: {np.degrees(best_angle):.1f}°")
    print(f"最终旋转角度: {np.degrees(final_angle):.1f}°")
    
    return final_angle


##############################################################################
def get_bottom_projection_polygon(obj, scale_factor=1.0):
    """获取对象底面在XY平面的投影多边形（不依赖scipy）"""
    # 获取所有顶点的XY投影
    points = []
    for vert in obj.data.vertices:
        world_coord = obj.matrix_world @ vert.co
        # 应用缩放因子
        x = world_coord.x * scale_factor
        y = world_coord.y * scale_factor
        points.append((x, y))
    
    if len(points) < 3:
        return None, None
    
    # 转换为numpy数组并去重
    points_array = np.array(points)
    unique_points = np.unique(points_array, axis=0)
    
    if len(unique_points) < 3:
        return None, None
    
    # 使用 Graham 扫描算法计算凸包（替代 scipy.ConvexHull）
    def convex_hull_graham(points):
        """Graham扫描算法计算凸包"""
        def cross_product(O, A, B):
            return (A[0] - O[0]) * (B[1] - O[1]) - (A[1] - O[1]) * (B[0] - O[0])
        
        points = sorted(set(map(tuple, points)))
        if len(points) <= 1:
            return points
        
        # 构建下凸包
        lower = []
        for p in points:
            while len(lower) >= 2 and cross_product(lower[-2], lower[-1], p) <= 0:
                lower.pop()
            lower.append(p)
        
        # 构建上凸包
        upper = []
        for p in reversed(points):
            while len(upper) >= 2 and cross_product(upper[-2], upper[-1], p) <= 0:
                upper.pop()
            upper.append(p)
        
        # 移除重复点并返回
        return lower[:-1] + upper[:-1]
    
    try:
        hull_points = convex_hull_graham(unique_points)
        if len(hull_points) < 3:
            return None, None
        
        hull_points = np.array(hull_points)
        
        # 计算中心点
        center = np.mean(hull_points, axis=0)
        
        return hull_points, center
    except Exception as e:
        print(f"凸包计算失败: {e}")
        return None, None

def rotate_points_around_center(points, angle_rad, center):
    """绕指定中心旋转点集"""
    if points is None:
        return None
    
    # 平移到原点
    centered_points = points - center
    
    # 旋转矩阵
    cos_a, sin_a = np.cos(angle_rad), np.sin(angle_rad)
    rotation_matrix = np.array([[cos_a, -sin_a], [sin_a, cos_a]])
    
    # 应用旋转
    rotated_points = centered_points @ rotation_matrix.T
    
    # 平移回原位置
    return rotated_points + center


def calculate_polygon_overlap_area_accurate(poly1, poly2):
    """更准确的多边形重叠面积计算"""
    if poly1 is None or poly2 is None:
        return 0.0
    
    try:
        # 使用 Sutherland-Hodgman 算法的简化实现
        def point_in_polygon(point, polygon):
            """判断点是否在多边形内部"""
            x, y = point
            n = len(polygon)
            inside = False
            
            p1x, p1y = polygon[0]
            for i in range(1, n + 1):
                p2x, p2y = polygon[i % n]
                if y > min(p1y, p2y):
                    if y <= max(p1y, p2y):
                        if x <= max(p1x, p2x):
                            if p1y != p2y:
                                xinters = (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                            if p1x == p2x or x <= xinters:
                                inside = not inside
                p1x, p1y = p2x, p2y
            
            return inside
        
        # 计算多边形面积
        def polygon_area(vertices):
            if len(vertices) < 3:
                return 0.0
            area = 0.0
            n = len(vertices)
            for i in range(n):
                j = (i + 1) % n
                area += vertices[i][0] * vertices[j][1]
                area -= vertices[j][0] * vertices[i][1]
            return abs(area) / 2.0
        
        # 简化方法：使用采样点估算重叠
        poly1_min = np.min(poly1, axis=0)
        poly1_max = np.max(poly1, axis=0)
        poly2_min = np.min(poly2, axis=0)
        poly2_max = np.max(poly2, axis=0)
        
        # 计算重叠区域边界框
        overlap_min = np.maximum(poly1_min, poly2_min)
        overlap_max = np.minimum(poly1_max, poly2_max)
        
        # 检查是否有重叠
        if np.any(overlap_min >= overlap_max):
            return 0.0
        
        # 在重叠区域内进行网格采样
        sample_density = 20  # 20x20网格
        x_samples = np.linspace(overlap_min[0], overlap_max[0], sample_density)
        y_samples = np.linspace(overlap_min[1], overlap_max[1], sample_density)
        
        overlap_count = 0
        total_samples = sample_density * sample_density
        
        for x in x_samples:
            for y in y_samples:
                point = (x, y)
                if point_in_polygon(point, poly1) and point_in_polygon(point, poly2):
                    overlap_count += 1
        
        # 估算重叠面积
        overlap_bbox_area = (overlap_max[0] - overlap_min[0]) * (overlap_max[1] - overlap_min[1])
        overlap_ratio = overlap_count / total_samples
        estimated_overlap = overlap_bbox_area * overlap_ratio
        
        return estimated_overlap
        
    except Exception as e:
        print(f"重叠面积计算失败: {e}")
        return 0.0

def calculate_iou_overlap(poly1, poly2):
    """基于IoU的重叠度计算（更简单但有效）"""
    if poly1 is None or poly2 is None:
        return 0.0
    
    try:
        # 计算两个多边形的边界框
        poly1_min = np.min(poly1, axis=0)
        poly1_max = np.max(poly1, axis=0)
        poly2_min = np.min(poly2, axis=0)
        poly2_max = np.max(poly2, axis=0)
        
        # 计算边界框面积
        poly1_area = (poly1_max[0] - poly1_min[0]) * (poly1_max[1] - poly1_min[1])
        poly2_area = (poly2_max[0] - poly2_min[0]) * (poly2_max[1] - poly2_min[1])
        
        # 计算重叠边界框
        overlap_min = np.maximum(poly1_min, poly2_min)
        overlap_max = np.minimum(poly1_max, poly2_max)
        
        # 检查是否有重叠
        if np.any(overlap_min >= overlap_max):
            return 0.0
        
        # 重叠面积
        overlap_area = (overlap_max[0] - overlap_min[0]) * (overlap_max[1] - overlap_min[1])
        
        # 计算IoU
        union_area = poly1_area + poly2_area - overlap_area
        iou = overlap_area / union_area if union_area > 0 else 0.0
        
        return iou
        
    except Exception as e:
        print(f"IoU计算失败: {e}")
        return 0.0

def calculate_centroid_distance_score(poly1, poly2):
    """基于质心距离的匹配分数"""
    if poly1 is None or poly2 is None:
        return 0.0
    
    try:
        centroid1 = np.mean(poly1, axis=0)
        centroid2 = np.mean(poly2, axis=0)
        
        distance = np.linalg.norm(centroid1 - centroid2)
        
        # 计算多边形的特征尺寸
        poly1_size = np.max(np.max(poly1, axis=0) - np.min(poly1, axis=0))
        poly2_size = np.max(np.max(poly2, axis=0) - np.min(poly2, axis=0))
        avg_size = (poly1_size + poly2_size) / 2
        
        # 距离越小，分数越高
        score = max(0, 1 - distance / avg_size)
        return score
        
    except Exception as e:
        print(f"质心距离计算失败: {e}")
        return 0.0

def calculate_optimal_rotation_by_overlap_improved(reference_obj, target_obj):
    """改进版：使用多种评分方法的组合"""
    print(f"=== 改进版投影重叠计算旋转角度 ===")
    
    # 先计算缩放因子
    scale_factor = calculate_scale_using_dimensions(reference_obj, target_obj)
    print(f"用于旋转计算的缩放因子: {scale_factor:.3f}")
    
    # 获取参考对象的底面投影多边形
    ref_polygon, ref_center = get_bottom_projection_polygon(reference_obj, scale_factor=1.0)
    if ref_polygon is None:
        print("警告: 无法获取参考对象投影，使用默认角度")
        return 0.0
    
    # 获取目标对象的底面投影多边形（应用缩放）
    target_polygon, target_center = get_bottom_projection_polygon(target_obj, scale_factor)
    if target_polygon is None:
        print("警告: 无法获取目标对象投影，使用默认角度")
        return 0.0
    
    print(f"参考对象投影顶点数: {len(ref_polygon)}")
    print(f"目标对象投影顶点数: {len(target_polygon)}")
    print(f"参考对象中心: ({ref_center[0]:.2f}, {ref_center[1]:.2f})")
    print(f"目标对象中心: ({target_center[0]:.2f}, {target_center[1]:.2f})")
    
    # 将目标多边形移动到参考中心（中心对齐）
    target_polygon_centered = target_polygon - target_center + ref_center
    
    # 测试不同的旋转角度
    # test_angles = np.linspace(0, 2 * np.pi, 4, endpoint=False)  # 0°, 90°, 180°, 270°

    # 0°, 45°, 90°, 135°, 180°, 225°, 270°, 315°
    test_angles = np.linspace(0, 2 * np.pi, 8, endpoint=False)

    best_angle = 0.0
    max_score = -1.0
    
    print("开始角度搜索...")
    scores = []
    
    for i, angle in enumerate(test_angles):
        # 旋转目标多边形
        rotated_target = rotate_points_around_center(target_polygon_centered, angle, ref_center)
        
        # 计算多种评分
        iou_score = calculate_iou_overlap(ref_polygon, rotated_target)
        distance_score = calculate_centroid_distance_score(ref_polygon, rotated_target)
        accurate_overlap = calculate_polygon_overlap_area_accurate(ref_polygon, rotated_target)
        
        # 组合评分（可调整权重）
        # combined_score = 0.4 * iou_score + 0.3 * distance_score + 0.3 * (accurate_overlap / 1000.0)
        combined_score = accurate_overlap  # 目前只用准确重叠面积评分
        
        scores.append((np.degrees(angle), iou_score, distance_score, accurate_overlap, combined_score))
        
        if combined_score > max_score:
            max_score = combined_score
            best_angle = angle
        
        print(f"  角度 {np.degrees(angle):6.1f}°: IoU={iou_score:.3f}, Dist={distance_score:.3f}, Overlap={accurate_overlap:.1f}, 总分={combined_score:.3f}")
    
    print(f"\n粗搜索最佳角度: {np.degrees(best_angle):.1f}°, 最高分数: {max_score:.3f}")
        
    
    # 标准化角度到[-π, π]
    def normalize_angle(angle):
        while angle > np.pi:
            angle -= 2 * np.pi
        while angle < -np.pi:
            angle += 2 * np.pi
        return angle
    
    # best_angle = normalize_angle(best_angle)

    final_angle = best_angle

    print(f"最高综合得分: {max_score:.3f}")
    print(f"最终旋转角度: {np.degrees(final_angle):.1f}°")
    
    return final_angle

# 修改主函数
def calculate_optimal_rotation2(reference_obj, target_obj):
    """主函数：使用改进的重叠计算方法"""
    try:
        # 使用改进的重叠面积方法
        rotation_angle = calculate_optimal_rotation_by_overlap_improved(reference_obj, target_obj)
        
    except Exception as e:
        print(f"改进重叠面积方法失败: {e}，使用备用方法")
        rotation_angle = 0.0  # 直接返回0度，避免复杂计算失败

    print(f"最终计算的旋转角度: {math.degrees(rotation_angle):.1f}°")
    
    return rotation_angle

##############################################################################


def adjust_path_road_scale(obj_a_path, target_obj):
    """道路缩放处理 - 复用new_osm_get_pos的逻辑"""
    imported_objects = import_obj_safe(obj_a_path, "ReferenceObject")
    if not imported_objects:
        return (1.0, 1.0, 1.0)
    
    reference_obj = imported_objects[0]
    reference_obj.dimensions[1] = 0  # Y轴设为0
    
    target_dimensions = get_object_dimensions(target_obj)
    source_dimensions = get_object_dimensions(reference_obj)
    
    scale_factors = []
    for i in [0, 2]:  # 只计算X和Z轴
        if target_dimensions[i] > 0.001:
            scale_factors.append(source_dimensions[i] / target_dimensions[i])
        else:
            scale_factors.append(1.0)
    
    bpy.data.objects.remove(reference_obj, do_unlink=True)
    return (scale_factors[0], 1.0, scale_factors[1])

def adjust_object_scale(obj_a_path, target_obj):
    """3D对象缩放处理 - 复用new_osm_get_pos的逻辑"""
    imported_objects = import_obj_safe(obj_a_path, "ReferenceObject")
    if not imported_objects:
        return (1.0, 1.0, 1.0)
    
    reference_obj = imported_objects[0]
    
    target_dimensions = get_object_dimensions(target_obj)
    source_dimensions = get_object_dimensions(reference_obj)
    
    scale_factors = []
    for i in range(3):
        if source_dimensions[i] > 0.001:
            scale_factors.append(target_dimensions[i] / source_dimensions[i])
        else:
            scale_factors.append(1.0)
    
    bpy.data.objects.remove(reference_obj, do_unlink=True)
    return scale_factors

def apply_transforms(obj):
    """应用变换"""
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

def get_object_bottom_z(obj):
    """获取对象最低点Z坐标"""
    min_z = float('inf')
    for vert in obj.data.vertices:
        world_coord = obj.matrix_world @ vert.co
        if world_coord.z < min_z:
            min_z = world_coord.z
    return min_z

def set_object_bottom_to_z_zero(obj):
    """将对象底部对齐到地面"""
    apply_transforms(obj)
    min_z = get_object_bottom_z(obj)
    if min_z != float('inf'):
        obj.location.z += -min_z

    print(f"对象 {obj.name} 底部从 {min_z:.3f} 移动到 0.000")
    # raise Exception("调试中断")


def create_default_material(obj_name, is_high_precision=False):
    """创建默认材质"""
    material = bpy.data.materials.new(name="Material_" + obj_name)
    material.use_nodes = True
    bsdf = material.node_tree.nodes["Principled BSDF"]
    
    if is_high_precision:
        # 高精度模型使用橙色区分
        bsdf.inputs['Base Color'].default_value = (0.9, 0.6, 0.3, 1.0)
    elif 'building' in obj_name:
        bsdf.inputs['Base Color'].default_value = (0.7, 0.7, 0.7, 1.0)
    elif 'path_road' in obj_name:
        bsdf.inputs['Base Color'].default_value = (0.3, 0.3, 0.3, 1.0)
    elif 'water' in obj_name:
        bsdf.inputs['Base Color'].default_value = (0.2, 0.4, 0.8, 1.0)
    elif 'vegetation' in obj_name or 'forest' in obj_name:
        bsdf.inputs['Base Color'].default_value = (0.2, 0.7, 0.2, 1.0)
    else:
        bsdf.inputs['Base Color'].default_value = (0.6, 0.6, 0.6, 1.0)
    
    return material

def import_obj_and_get_centroids_all(obj_file_path):
    """导入OBJ并获取所有对象的中心点坐标"""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.obj(filepath=obj_file_path)
    
    object_centroids = {}
    
    for obj in bpy.context.scene.objects:
        if obj.type == 'MESH':
            mesh = obj.data
            if len(mesh.vertices) > 0:
                total_vert = len(mesh.vertices)
                local_center = sum((vert.co for vert in mesh.vertices), Vector()) / total_vert
                global_center = obj.matrix_world @ local_center
                object_centroids[obj.name] = tuple(global_center)
    
    # 清理场景
    for obj in bpy.context.scene.objects:
        if obj.type == 'MESH':
            bpy.data.objects.remove(obj, do_unlink=True)
    
    return object_centroids

def apply_rotation_and_transforms(obj, rotation_angle):
    """应用旋转并确保变换被正确应用到GLTF导出"""
    print(f"对象 {obj.name} 应用旋转: {math.degrees(rotation_angle):.1f}°")
    
    # 确保对象是活动对象
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.select_all(action='DESELECT')
    obj.select_set(True)
    
    # 记录原始旋转
    original_rotation = obj.rotation_euler.copy()
    
    
    # 应用Z轴旋转
    obj.rotation_mode = 'XYZ'
    obj.rotation_euler[2] += rotation_angle
    
    print(f"旋转前: {math.degrees(original_rotation[2]):.1f}°")
    print(f"旋转后: {math.degrees(obj.rotation_euler[2]):.1f}°")
    
    # 强制更新场景
    bpy.context.view_layer.update()
    
    # 应用旋转变换到网格数据（关键步骤！）
    try:
        bpy.ops.object.transform_apply(location=False, rotation=True, scale=False)
        print("旋转变换已应用到网格数据")
    except Exception as e:
        print(f"警告: 无法应用旋转变换: {e}")
    
    return



def replace_specific_building(obj_save_path, osm_info, building_replacements, export_path):
    """
    替换指定建筑的主函数
    
    Args:
        obj_save_path: 原始OSM对象保存路径
        osm_info: 从map_all/mesh.obj提取的位置信息
        building_replacements: 替换映射 [(high_precision_path, low_precision_name), ...]
        export_path: 输出路径
    """
    print("开始替换指定建筑...")

    if bpy.context.scene.world is None:
        bpy.context.scene.world = bpy.data.worlds.new("DefaultWorld")
    world = bpy.context.scene.world
    world.use_nodes = True
    print("World节点已启用")    
    
    # 创建场景根对象
    scene_obj = bpy.data.objects.new("SceneObject", None)
    bpy.context.collection.objects.link(scene_obj)
    
    # 收集要替换的建筑名称
    buildings_to_replace = {low_precision_name for _, low_precision_name in building_replacements}
    print(f"将替换以下建筑: {buildings_to_replace}")
    
    loaded_count = 0

    log_info = {}
    
    # 1. 加载所有原始对象（包括要替换的建筑，用于生成参考场景）
    print("加载原始对象...")
    replaced_building_objects = {}  # 记录要替换的建筑对象，后续移除
    for obj_name in osm_info.keys():
        # 跳过Cube对象
        if "Cube" in obj_name:
            continue
        
        # 检查mesh文件是否存在
        # NOTICE: Use calibrated mesh in updated_data/mesh.obj
        mesh_path = os.path.join(obj_save_path, obj_name, "updated_data/mesh.obj")
        if not os.path.exists(mesh_path):
            backup_mesh_path = os.path.join(obj_save_path, obj_name, "mesh.obj")
            if not os.path.exists(backup_mesh_path):
                print(f"警告: mesh文件不存在 {obj_name}")
                continue
            mesh_path = backup_mesh_path
        
        assert os.path.exists(mesh_path), f"mesh文件不存在 {obj_name}"

        # 导入对象
        imported_objects = import_obj_safe(mesh_path, obj_name)
        if not imported_objects:
            continue
        
        obj = imported_objects[0]
        
        # 创建材质
        material = create_default_material(obj_name)
        if obj.data.materials:
            obj.data.materials[0] = material
        else:
            obj.data.materials.append(material)
        
        # 位置处理：保持原始相对位置（基于new_osm_get_pos的逻辑）
        # obj.location = osm_info[obj_name]  # 注释掉，使用原始位置
        
        # 根据对象类型应用缩放
        try:
            if 'path_road' in obj_name:
                scale = adjust_path_road_scale(mesh_path, obj)
                obj.scale = scale
                set_object_bottom_to_z_zero(obj)
            elif 'vegetation' in obj_name:
                scale = adjust_path_road_scale(mesh_path, obj)
                obj.scale = scale
                set_object_bottom_to_z_zero(obj)
            elif 'building' in obj_name or 'forest' in obj_name or 'water' in obj_name or 'area' in obj_name:
                scale = adjust_object_scale(mesh_path, obj)
                obj.scale = scale
                set_object_bottom_to_z_zero(obj)
        except Exception as e:
            print(f"警告: 处理对象 {obj_name} 时出错: {e}")
        
        # 设置父子关系
        obj.parent = scene_obj
        loaded_count += 1
        print(f"已加载: {obj_name}")
        
        # 记录要替换的建筑对象
        if obj_name in buildings_to_replace:
            replaced_building_objects[obj_name] = obj
    
    # 1.5 保存参考场景的.blend文件（所有原始低精度模型）
    reference_blend_path = os.path.join(os.path.dirname(export_path), 'osm_reference.blend')
    reference_blend_path = os.path.abspath(reference_blend_path)
    os.makedirs(os.path.dirname(reference_blend_path), exist_ok=True)
    print(f"\n保存参考场景（所有原始低精度模型）到: {reference_blend_path}")
    bpy.ops.wm.save_as_mainfile(filepath=reference_blend_path)
    print("参考场景保存完成!")
    
    # 1.6 从场景中移除要替换的建筑对象，为高精度模型腾位
    for obj_name, obj in replaced_building_objects.items():
        print(f"从场景移除要替换的建筑: {obj_name}")
        bpy.data.objects.remove(obj, do_unlink=True)
        loaded_count -= 1

    return
    
    # 2. 导入高精度替换模型
    print("导入高精度替换模型...")
    for high_precision_path, low_precision_name in building_replacements:
        log_info[low_precision_name] = {
            "high_precision_path": high_precision_path,
            "scale_factor": None,
            "rotation_angle_degrees": None,
        }
        if not os.path.exists(high_precision_path):
            print(f"警告: 高精度模型不存在 {high_precision_path}")
            continue
        
        if low_precision_name not in osm_info:
            print(f"警告: 找不到原始建筑位置信息 {low_precision_name}")
            continue
        
        # 获取低精度建筑用于参考缩放
        low_precision_mesh_path = os.path.join(obj_save_path, low_precision_name, "updated_data/mesh.obj")
        if not os.path.exists(low_precision_mesh_path):
            print(f"警告: 找不到低精度建筑mesh文件 {low_precision_mesh_path}")
            continue
        
        # 导入低精度建筑作为参考
        reference_objects = import_obj_safe(low_precision_mesh_path, f"Reference_{low_precision_name}")
        if not reference_objects:
            print(f"警告: 无法导入参考建筑 {low_precision_mesh_path}")
            raise NotImplementedError
            continue
        
        reference_obj = reference_objects[0]
        
        # 导入高精度模型
        imported_objects = import_model_safe(high_precision_path, f"HighPrecision_{low_precision_name}")
        if not imported_objects:
            # 清理参考对象
            # bpy.data.objects.remove(reference_obj, do_unlink=True)
            # raise NotImplementedError

            # Fall back to low precision model
            print(f"警告: 无法导入高精度模型，使用低精度模型替代 {low_precision_name}")

            continue
        
        high_precision_obj = imported_objects[0]
        
        print(f"\n=== 处理建筑替换: {low_precision_name} ===")
        
        # # ✅ 关键步骤1：计算最优旋转角度
        try:
            # rotation_angle = calculate_optimal_rotation(reference_obj, high_precision_obj)            
            # # 应用旋转（绕Z轴旋转）
            rotation_angle = calculate_optimal_rotation2(reference_obj, high_precision_obj)

            # rotation_angle2 = calculate_optimal_rotation_by_vectors_improved(reference_obj, high_precision_obj)

            apply_rotation_and_transforms(high_precision_obj, rotation_angle)
            pass 

        except Exception as e:
            print(f"警告: 旋转计算失败，使用默认角度: {e}")
            rotation_angle = 0.0

        # print(f"初始旋转角度: {math.degrees(rotation_angle):.1f}°")

        # ✅ 关键步骤2：根据体积比计算缩放因子
        volume_scale_factor = calculate_scale_using_dimensions(reference_obj, high_precision_obj)
        high_precision_obj.scale = (volume_scale_factor, volume_scale_factor, volume_scale_factor)
        

        # 清理参考对象
        bpy.data.objects.remove(reference_obj, do_unlink=True)
        
        # 创建高精度模型的特殊材质（如果没有自带材质）
        if not high_precision_obj.data.materials:
            material = create_default_material(f"HighPrecision_{low_precision_name}", is_high_precision=True)
            high_precision_obj.data.materials.append(material)
        

        # 设置到原始建筑的位置
        original_position = osm_info[low_precision_name]
        high_precision_obj.location = original_position
        
        log_info[low_precision_name]["scale_factor"] = volume_scale_factor
        log_info[low_precision_name]["rotation_angle_degrees"] = math.degrees(rotation_angle)
        log_info[low_precision_name]["original_position"] = original_position

        # 对齐到地面
        set_object_bottom_to_z_zero(high_precision_obj)
        
        # 设置父子关系
        high_precision_obj.parent = scene_obj
        print(f"已替换建筑: {low_precision_name} -> {os.path.basename(high_precision_path)}")
        # print(f"  缩放: {area_scale_factor:.3f}, 旋转: {math.degrees(rotation_angle):.1f}°")
        loaded_count += 1
    
    print(f"\n总共加载了 {loaded_count} 个对象")
    
    if loaded_count == 0:
        print("错误: 没有成功加载任何对象!")
        return
    
    # 确保导出目录存在
    os.makedirs(os.path.dirname(export_path), exist_ok=True)

    with open(os.path.join(os.path.dirname(export_path), 'log_info.json'), 'w') as f:
        json.dump(log_info, f, ensure_ascii=False, indent=4)

    blend_file_path = export_path.replace('.gltf', '.blend')
    blend_file_path = os.path.abspath(blend_file_path)  # 关键修改：转换为绝对路径

    print(f"保存当前场景到: {blend_file_path}")
    bpy.ops.wm.save_as_mainfile(filepath=blend_file_path)


    # 导出最终场景
    print(f"导出场景到: {export_path}")
    bpy.ops.export_scene.gltf(
        filepath=export_path, 
        export_format='GLTF_SEPARATE',
        export_materials='EXPORT'
    )
    print("场景导出完成!")

# =====================================================================
# Environment-layer integration (roads / parcels / trees)
# Called after replace_specific_building when --road_blend / --parcel_blend
# / --tree_json flags are passed. Each helper is a no-op if its argument
# is empty, so the original behaviour is preserved when env is omitted.
# =====================================================================

def _ensure_collection(name: str):
    if name in bpy.data.collections:
        return bpy.data.collections[name]
    col = bpy.data.collections.new(name)
    bpy.context.scene.collection.children.link(col)
    return col


def _append_collections_from_blend(blend_path: str, collection_names, target_collection_name: str):
    """Append every object from the named source collections into a fresh
    collection in the current scene. Uses bpy.data.libraries.load to pull
    from a sibling .blend without opening it as the main file."""
    if not blend_path or not os.path.exists(blend_path):
        print(f"[env] skip append (missing): {blend_path!r}")
        return 0

    print(f"[env] appending from {blend_path}")
    with bpy.data.libraries.load(blend_path, link=False) as (src, dst):
        wanted = [c for c in collection_names if c in (src.collections or [])]
        if wanted:
            dst.collections = wanted
        else:
            # Fall back to importing every object directly.
            dst.objects = list(src.objects or [])

    target_col = _ensure_collection(target_collection_name)
    appended = 0

    if 'collections' in dir(dst):
        # We loaded collections; link their objects into target_col.
        for col in dst.collections or []:
            if col is None:
                continue
            for obj in col.objects:
                if obj.name not in target_col.objects:
                    target_col.objects.link(obj)
                appended += 1
            # Best-effort: drop the source collection after re-linking objects.
            try:
                bpy.data.collections.remove(col)
            except Exception:
                pass

    for obj in dst.objects or []:
        if obj is None:
            continue
        if obj.name not in target_col.objects:
            target_col.objects.link(obj)
        appended += 1

    print(f"[env] {target_collection_name}: appended {appended} object(s)")
    return appended


def _import_tree_template(tree_mesh_path: str):
    """Import the user-provided tree base mesh and return the resulting
    Blender object (the first MESH found). Returns None on failure."""
    if not tree_mesh_path or not os.path.exists(tree_mesh_path):
        return None

    objects_before = set(bpy.data.objects)
    ext = os.path.splitext(tree_mesh_path)[1].lower()
    try:
        if ext in (".glb", ".gltf"):
            bpy.ops.import_scene.gltf(filepath=tree_mesh_path)
        elif ext == ".fbx":
            bpy.ops.import_scene.fbx(filepath=tree_mesh_path)
        elif ext == ".obj":
            bpy.ops.import_scene.obj(filepath=tree_mesh_path)
        else:
            print(f"[env] unsupported tree mesh ext {ext}; skip")
            return None
    except Exception as e:
        print(f"[env] tree mesh import failed: {e}")
        return None

    new_objects = list(set(bpy.data.objects) - objects_before)
    template = next((o for o in new_objects if o.type == "MESH"), None)
    # Drop any non-mesh leftovers (cameras, lights, empties from gltf wrappers).
    for obj in new_objects:
        if obj is not template and obj.type != "MESH":
            try:
                bpy.data.objects.remove(obj, do_unlink=True)
            except Exception:
                pass
    if template is None:
        print("[env] tree mesh contained no MESH object; skip")
    return template


def _instance_trees(tree_json_path: str, tree_mesh_path: str):
    """Place tree instances from `tree_json_path`. If `tree_mesh_path` is
    given, every instance shares the template's mesh data (linked-mesh
    instancing) — this keeps memory bounded for 100k+ trees. Otherwise we
    drop Empty objects carrying position/scale/type as custom properties."""
    if not tree_json_path or not os.path.exists(tree_json_path):
        if tree_json_path:
            print(f"[env] skip trees (missing JSON): {tree_json_path!r}")
        return 0

    with open(tree_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    trees = data.get("trees", []) if isinstance(data, dict) else data
    if not trees:
        print("[env] trees JSON contained no entries")
        return 0

    target_col = _ensure_collection("EnvTrees")

    template = _import_tree_template(tree_mesh_path) if tree_mesh_path else None
    if template is not None:
        # Move the template into the EnvTrees collection so it's owned correctly.
        for col in list(template.users_collection):
            try:
                col.objects.unlink(template)
            except Exception:
                pass
        target_col.objects.link(template)
        template_data = template.data
        # Hide the template itself; only instances should be visible.
        template.hide_set(True)

    placed = 0
    for tree in trees:
        pos = tree.get("position", [0.0, 0.0, 0.0])
        scale = float(tree.get("scale", 1.0))
        tree_type = int(tree.get("tree_type", 0))
        x, y, z = (pos + [0.0, 0.0, 0.0])[:3]

        if template is not None:
            obj = bpy.data.objects.new(f"Tree_{placed:06d}", template_data)
        else:
            obj = bpy.data.objects.new(f"Tree_{placed:06d}", None)
        obj.location = (x, y, z)
        obj.scale = (scale, scale, scale)
        obj["tree_type"] = tree_type
        obj["ndvi"] = float(tree.get("ndvi", 0.0))
        target_col.objects.link(obj)
        placed += 1

    print(f"[env] EnvTrees: placed {placed} instance(s) (template={'yes' if template is not None else 'no'})")
    return placed


def _integrate_environment_layers(args):
    """Read env flags off the parsed argparse Namespace and absorb each
    non-empty input into the current scene. Returns True if at least one
    layer was added, so the caller knows whether to (re-)export."""
    added = 0
    if args.road_blend:
        added += _append_collections_from_blend(
            args.road_blend, ["Roads", "Junctions"], "EnvRoads"
        )
    if args.parcel_blend:
        added += _append_collections_from_blend(
            args.parcel_blend, ["LandParcels"], "EnvParcels"
        )
    if args.tree_json:
        added += _instance_trees(args.tree_json, args.tree_mesh)
    return added > 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="替换指定建筑")
    parser.add_argument("--obj_save_path", type=str, required=True, help="OSM对象保存路径")
    parser.add_argument("--output_path", type=str, default="", help="输出路径")
    # Environment-layer integration (all optional)
    parser.add_argument("--road_blend", type=str, default="",
                        help="可选：urbanworld env roads 输出的 .blend，按 Roads/Junctions 集合 append 进场景")
    parser.add_argument("--parcel_blend", type=str, default="",
                        help="可选：urbanworld env parcel-mesh 输出的 .blend，按 LandParcels 集合 append 进场景")
    parser.add_argument("--tree_json", type=str, default="",
                        help="可选：urbanworld env trees 输出的 JSON")
    parser.add_argument("--tree_mesh", type=str, default="",
                        help="可选：树木 base mesh（.glb/.fbx/.obj）；与 --tree_json 配合使用，缺省则只放占位 Empty")

    argv = sys.argv[sys.argv.index("--") + 1:]
    args = parser.parse_args(argv)
    
    # 在主函数开始时清空场景
    bpy.ops.wm.read_factory_settings(use_empty=True)
    
    # 解析建筑替换信息
    building_replacements = []



    data_dir = args.obj_save_path

    # For every dir in data_dir, if meta_info.json exists, read target_lat and target_lng from it
    for dir_name in os.listdir(data_dir):
        dir_path = os.path.join(data_dir, dir_name)
        if os.path.isdir(dir_path):

            if not os.path.exists(os.path.join(dir_path, "meta_info.json")):
                print(f"No meta_info.json found in {dir_path}, assuming not a building, skipping")
                continue

            mesh_dir_name = "gen_mesh_plus"
            if os.path.exists(os.path.join(dir_path, "gen_mesh_reflected")):
                mesh_dir_name = "gen_mesh_reflected"
            elif os.path.exists(os.path.join(dir_path, "gen_mesh_plus")):
                mesh_dir_name = "gen_mesh_plus"
            else:
                raise ValueError(f"No mesh directory found in {dir_path}")            

            gen_mesh = os.path.join(dir_path, mesh_dir_name, f"{dir_name}_textured_processed.glb")
            # gen_mesh_backup = os.path.join(dir_path, "gen_mesh", f"{dir_name}_textured_processed.glb")
            og_mesh = os.path.join(dir_path, "updated_data/mesh.obj")
            if os.path.exists(gen_mesh) and os.path.exists(og_mesh):
                building_replacements.append((gen_mesh.strip(), dir_name.strip()))
                
    # building_replacements = []
    
    print(f"建筑替换数量: {len(building_replacements)}")
    for high_path, low_name in building_replacements:
        print(f"  {low_name} -> {os.path.basename(high_path)}")
    # exit(0)


    # 获取原始场景信息
    map_all_path = os.path.join(args.obj_save_path, 'map_all/mesh.obj')
    if not os.path.exists(map_all_path):
        print(f"错误: 找不到参考文件 {map_all_path}")
        sys.exit(1)
    
    osm_info = import_obj_and_get_centroids_all(map_all_path)
    print(f"找到 {len(osm_info)} 个原始对象")
    print(osm_info)

    # position_counts = {}
    # for obj_name, position in osm_info.items():
    #     pos_key = f"{position[0]:.3f},{position[1]:.3f},{position[2]:.3f}"
    #     if pos_key not in position_counts:
    #         position_counts[pos_key] = []
    #     position_counts[pos_key].append(obj_name)
    
    # print(f"从OSM提取的对象数: {len(osm_info)}")
    
    # duplicates_in_osm = {k: v for k, v in position_counts.items() if len(v) > 1}
    # if duplicates_in_osm:
    #     print(f"⚠️ OSM文件中就存在重复位置:")
    #     for pos, names in duplicates_in_osm.items():
    #         print(f"  位置 {pos}: {names}")
    # else:
    #     print("✅ OSM文件中没有重复位置")
            

    

    # raise NotImplementedError

    # 设置输出路径
    if not args.output_path:
        if len(building_replacements) == 0:
            print("没有指定替换建筑，输出路径未设置，使用默认路径")
            output_path = os.path.join(args.obj_save_path, 'gltf_model_original/combined.gltf')
        else:
            output_path = os.path.join(args.obj_save_path, 'gltf_model_replaced/combined.gltf')
    else:
        output_path = args.output_path
    
    # 执行替换
    replace_specific_building(
        obj_save_path=args.obj_save_path,
        osm_info=osm_info,
        building_replacements=building_replacements,
        export_path=output_path
    )

    # 环境层整合（道路 / 地块 / 树木）。若三个 flag 全为空则什么都不做。
    env_added = _integrate_environment_layers(args)
    if env_added:
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        env_blend_path = os.path.abspath(output_path.replace(".gltf", "_with_env.blend"))
        print(f"[env] saving combined scene with environment to: {env_blend_path}")
        bpy.ops.wm.save_as_mainfile(filepath=env_blend_path)

        env_gltf_path = os.path.abspath(output_path)
        print(f"[env] exporting GLTF: {env_gltf_path}")
        try:
            bpy.ops.export_scene.gltf(
                filepath=env_gltf_path,
                export_format="GLTF_SEPARATE",
                export_materials="EXPORT",
            )
        except Exception as e:
            print(f"[env] GLTF export failed: {e}")

    print("Save path:", output_path)
    print("建筑替换完成!")