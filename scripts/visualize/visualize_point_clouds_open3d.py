import os
import numpy as np
import open3d as o3d
import argparse
from scipy.spatial.transform import Rotation as R
from scipy.spatial.distance import cdist
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hoir_net.utils.utils import (
    get_mano_layer,
    generate_hand_pcd,
    generate_object_pcd,
    load_npy_data,
    generate_gradient
)

def sample_surface_points(vertices, faces, num_points):
    """
    从mesh表面采样更多的点来增加点云密度

    Args:
        vertices: 顶点 (N, 3)
        faces: 面 (M, 3)
        num_points: 要采样的点数

    Returns:
        采样后的点云 (num_points, 3)
    """
    # 创建Open3D mesh
    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(vertices)
    mesh.triangles = o3d.utility.Vector3iVector(faces)

    # 从表面采样点
    pcd = mesh.sample_points_uniformly(number_of_points=num_points)
    return np.asarray(pcd.points)

def generate_dense_hand_pcd(
    hand_pca, hand_rot, hand_transl, hand_betas, mano_layer, density_factor=3
):
    """
    生成密度更高的手部点云

    Args:
        hand_pca: 手部PCA参数 (T, 45)
        hand_rot: 手部旋转参数 (T, 3)
        hand_transl: 手部平移参数 (T, 3)
        hand_betas: 手部形状参数 (1, 10)
        mano_layer: MANO模型层
        density_factor: 密度倍数，增加点云密度

    Returns:
        密集的手部点云 (T, N*density_factor, 3)
    """
    # 先生成基础的手部点云
    base_hand_pcds = generate_hand_pcd(hand_pca, hand_rot, hand_transl, hand_betas, mano_layer)

    # 获取MANO的faces信息
    faces = mano_layer.th_faces.numpy()

    # 为每一帧生成更密集的点云
    dense_pcds = []
    for i in range(len(base_hand_pcds)):
        vertices = base_hand_pcds[i]
        # 采样更多点
        target_points = len(vertices) * density_factor
        dense_points = sample_surface_points(vertices, faces, target_points)
        dense_pcds.append(dense_points)

    return np.array(dense_pcds)

def create_time_gradient_colors_with_transparency(num_frames, start_color=[0, 0, 1], end_color=[0, 0.5, 1],
                                                start_alpha=0.3, end_alpha=1.0):
    """
    创建带透明度的时间渐变颜色

    Args:
        num_frames: 帧数
        start_color: 起始颜色 RGB [0,1]
        end_color: 结束颜色 RGB [0,1]
        start_alpha: 起始透明度 [0,1]，0为完全透明，1为完全不透明
        end_alpha: 结束透明度 [0,1]

    Returns:
        颜色数组 (num_frames, 3)，已考虑透明度效果
    """
    colors = []
    background_color = np.array([1.0, 1.0, 1.0])  # 白色背景，用于模拟透明度

    for i in range(num_frames):
        ratio = i / (num_frames - 1) if num_frames > 1 else 0

        # 计算基础颜色
        base_color = np.array([
            start_color[0] + (end_color[0] - start_color[0]) * ratio,
            start_color[1] + (end_color[1] - start_color[1]) * ratio,
            start_color[2] + (end_color[2] - start_color[2]) * ratio
        ])

        # 计算当前帧的透明度
        alpha = start_alpha + (end_alpha - start_alpha) * ratio

        # 通过与背景色混合来模拟透明度效果
        # final_color = alpha * base_color + (1 - alpha) * background_color
        final_color = alpha * base_color + (1 - alpha) * background_color

        # 确保颜色值在[0,1]范围内
        final_color = np.clip(final_color, 0.0, 1.0)

        colors.append(final_color.tolist())

    return np.array(colors)

def create_gradient_colors_by_dimension(points, base_color=[0, 0, 1], dim=2, reverse=False, intensity=1.0, global_range=None):
    """
    根据点云在某个维度的坐标生成渐变色

    Args:
        points: 点云坐标 (N, 3)
        base_color: 基础颜色 [R, G, B]
        dim: 使用哪个维度进行渐变 (0=X, 1=Y, 2=Z)
        reverse: 是否反转渐变方向
        intensity: 渐变强度 (0.1-3.0)，值越大渐变越明显
        global_range: 全局坐标范围 (min_coord, max_coord)，用于统一归一化

    Returns:
        颜色数组 (N, 3)
    """
    if len(points) == 0:
        return np.array([]).reshape(0, 3)

    # 获取指定维度的坐标
    coords = points[:, dim]

    # 使用全局范围或局部范围进行归一化
    if global_range is not None:
        min_coord, max_coord = global_range
    else:
        min_coord = coords.min()
        max_coord = coords.max()

    if max_coord == min_coord:
        # 如果所有点在该维度上坐标相同，使用统一颜色
        return np.tile(base_color, (len(points), 1))

    # 归一化到[0,1]范围，但要处理超出范围的情况
    normalized_coords = (coords - min_coord) / (max_coord - min_coord)
    normalized_coords = np.clip(normalized_coords, 0.0, 1.0)  # 确保在[0,1]范围内

    if reverse:
        normalized_coords = 1.0 - normalized_coords

    # 创建可调节强度的渐变色：从很浅的颜色到很深的颜色
    colors = []

    # 限制强度参数在合理范围内
    intensity = max(0.1, min(3.0, intensity))

    for coord in normalized_coords:
        # 使用强度参数来控制渐变的明显程度
        # coord = 0 表示最低点，coord = 1 表示最高点

        # 计算颜色因子（应用强度）
        color_factor = coord ** (1.0 / intensity)  # 强度越大，渐变越明显

        if color_factor < 0.5:
            # 浅色区域：混合白色创建浅色效果
            white_factor = (1.0 - 2 * color_factor) * intensity * 0.4  # 强度影响白色混合程度
            base_intensity = 0.3 + 0.5 * (2 * color_factor)  # 基础强度

            color = [
                min(1.0, base_color[0] * base_intensity + white_factor),
                min(1.0, base_color[1] * base_intensity + white_factor),
                min(1.0, base_color[2] * base_intensity + white_factor)
            ]
        else:
            # 深色区域：增加饱和度和深度
            dark_factor = (color_factor - 0.5) * 2  # 0到1
            base_intensity = 0.8 + 0.2 * dark_factor

            # 强度越大，深色越深
            dark_enhancement = dark_factor * intensity * 0.2
            color = [
                max(0.0, base_color[0] * base_intensity - dark_enhancement),
                max(0.0, base_color[1] * base_intensity - dark_enhancement),
                max(0.0, base_color[2] * base_intensity - dark_enhancement)
            ]

        colors.append(color)

    return np.array(colors)

def create_rainbow_colors_by_dimension(points, dim=2, reverse=False, global_range=None):
    """
    根据点云在某个维度的坐标生成彩虹色

    Args:
        points: 点云坐标 (N, 3)
        dim: 使用哪个维度进行渐变 (0=X, 1=Y, 2=Z)
        reverse: 是否反转彩虹方向
        global_range: 全局坐标范围 (min_coord, max_coord)，用于统一归一化

    Returns:
        颜色数组 (N, 3)
    """
    if len(points) == 0:
        return np.array([]).reshape(0, 3)

    # 获取指定维度的坐标
    coords = points[:, dim]

    # 使用全局范围或局部范围进行归一化
    if global_range is not None:
        min_coord, max_coord = global_range
    else:
        min_coord = coords.min()
        max_coord = coords.max()

    if max_coord == min_coord:
        # 如果所有点在该维度上坐标相同，使用中间的彩虹色
        return np.tile([0.0, 1.0, 0.0], (len(points), 1))  # 绿色

    # 归一化到[0,1]范围
    normalized_coords = (coords - min_coord) / (max_coord - min_coord)
    normalized_coords = np.clip(normalized_coords, 0.0, 1.0)

    if reverse:
        normalized_coords = 1.0 - normalized_coords

    # 生成彩虹色：使用HSV颜色空间，完整的彩虹光谱
    colors = []
    for coord in normalized_coords:
        # 将坐标映射到完整的彩虹色相（0-360度，完整光谱）
        # 红(0°) -> 橙(30°) -> 黄(60°) -> 绿(120°) -> 青(180°) -> 蓝(240°) -> 紫(300°) -> 品红(360°)
        hue = coord * 360.0  # 从红色到品红，完整光谱

        # 转换HSV到RGB，使用更鲜艳的参数
        saturation = 0.9  # 稍微降低饱和度，避免过于刺眼
        value = 1.0      # 保持最大亮度

        # HSV到RGB的转换
        h = hue / 60.0
        c = value * saturation
        x = c * (1 - abs((h % 2) - 1))
        m = value - c

        if 0 <= h < 1:
            r, g, b = c, x, 0
        elif 1 <= h < 2:
            r, g, b = x, c, 0
        elif 2 <= h < 3:
            r, g, b = 0, c, x
        elif 3 <= h < 4:
            r, g, b = 0, x, c
        elif 4 <= h < 5:
            r, g, b = x, 0, c
        else:  # 5 <= h < 6
            r, g, b = c, 0, x

        # 添加m来获得最终RGB值
        color = [r + m, g + m, b + m]
        colors.append(color)

    return np.array(colors)

def farthest_point_sample(points, num_samples):
    """
    最远点采样（FPS）算法

    Args:
        points: 输入点云 (N, 3)
        num_samples: 需要采样的点数

    Returns:
        采样点的索引 (K,) 其中 K = min(num_samples, N)
    """
    N = points.shape[0]
    if N == 0:
        return np.array([])

    num_samples = min(num_samples, N)
    if num_samples == N:
        return np.arange(N)

    # 初始化距离矩阵
    distances = np.full(N, np.inf)
    selected_indices = []

    # 随机选择第一个点
    current_idx = np.random.randint(0, N)
    selected_indices.append(current_idx)

    # 更新到第一个点的距离
    distances = np.minimum(distances, np.linalg.norm(points - points[current_idx], axis=1))

    # 迭代选择最远点
    for _ in range(num_samples - 1):
        # 选择距离已选点最远的点
        current_idx = np.argmax(distances)
        selected_indices.append(current_idx)

        # 更新到新选择点的距离
        new_distances = np.linalg.norm(points - points[current_idx], axis=1)
        distances = np.minimum(distances, new_distances)

    return np.array(selected_indices)

def ball_query(centers, points, radius, max_neighbors=32):
    """
    球查询：为每个中心点找到半径内的邻居

    Args:
        centers: 中心点 (K, 3)
        points: 所有点 (N, 3)
        radius: 查询半径
        max_neighbors: 每个中心点最大邻居数

    Returns:
        neighbor_indices: 每个中心点的邻居索引 (K, max_neighbors)
                         如果邻居不足，用-1填充
    """
    K = centers.shape[0]
    N = points.shape[0]

    neighbor_indices = np.full((K, max_neighbors), -1, dtype=int)

    for i, center in enumerate(centers):
        # 计算到中心点的距离
        distances = np.linalg.norm(points - center, axis=1)

        # 找到半径内的点
        within_radius = np.where(distances <= radius)[0]

        # 如果邻居太少，选择最近的点
        if len(within_radius) < max_neighbors:
            # 选择最近的 max_neighbors 个点
            sorted_indices = np.argsort(distances)
            selected_indices = sorted_indices[:max_neighbors]
        else:
            # 随机选择 max_neighbors 个邻居
            selected_indices = np.random.choice(within_radius, max_neighbors, replace=False)

        # 填充邻居索引
        num_neighbors = len(selected_indices)
        neighbor_indices[i, :num_neighbors] = selected_indices

    return neighbor_indices

def create_cluster_rainbow_colors(points, num_clusters=32, radius=0.05, max_neighbors=32):
    """
    基于聚类的彩虹色生成，类似TokenPointNet的做法

    Args:
        points: 点云坐标 (N, 3)
        num_clusters: 聚类中心数量（对应TokenPointNet中的K）
        radius: 球查询半径
        max_neighbors: 每个聚类最大邻居数

    Returns:
        颜色数组 (N, 3)
    """
    if len(points) == 0:
        return np.array([]).reshape(0, 3)

    N = points.shape[0]

    # 如果点数太少，直接用渐变色
    if N < num_clusters:
        normalized_coords = np.linspace(0, 1, N)
    else:
        # 1. 使用FPS采样获得聚类中心
        center_indices = farthest_point_sample(points, num_clusters)
        centers = points[center_indices]

        # 2. 使用球查询为每个中心找邻居
        neighbor_indices = ball_query(centers, points, radius, max_neighbors)

        # 3. 为每个点分配所属的聚类
        point_cluster_assignment = np.full(N, -1, dtype=int)

        for cluster_id, neighbors in enumerate(neighbor_indices):
            # 过滤掉-1的无效邻居
            valid_neighbors = neighbors[neighbors >= 0]
            point_cluster_assignment[valid_neighbors] = cluster_id

        # 4. 处理未被分配的点（分配给最近的聚类中心）
        unassigned_mask = point_cluster_assignment == -1
        if np.any(unassigned_mask):
            unassigned_points = points[unassigned_mask]
            # 计算到所有中心的距离
            distances = cdist(unassigned_points, centers)
            # 分配给最近的中心
            closest_centers = np.argmin(distances, axis=1)
            point_cluster_assignment[unassigned_mask] = closest_centers

        # 5. 归一化聚类ID到[0,1]范围用于颜色映射
        normalized_coords = point_cluster_assignment / max(1, num_clusters - 1)

    # 6. 生成彩虹色
    colors = []
    for coord in normalized_coords:
        # 将聚类ID映射到彩虹色相
        hue = coord * 360.0  # 完整彩虹光谱

        # 转换HSV到RGB
        saturation = 0.9
        value = 1.0

        h = hue / 60.0
        c = value * saturation
        x = c * (1 - abs((h % 2) - 1))
        m = value - c

        if 0 <= h < 1:
            r, g, b = c, x, 0
        elif 1 <= h < 2:
            r, g, b = x, c, 0
        elif 2 <= h < 3:
            r, g, b = 0, c, x
        elif 3 <= h < 4:
            r, g, b = 0, x, c
        elif 4 <= h < 5:
            r, g, b = x, 0, c
        else:  # 5 <= h < 6
            r, g, b = c, 0, x

        color = [r + m, g + m, b + m]
        colors.append(color)

    return np.array(colors)

def get_mano_joint_positions(hand_pca, hand_rot, hand_transl, hand_betas, mano_layer):
    """
    获取MANO模型的关节位置

    Args:
        hand_pca: 手部PCA参数 (T, 45)
        hand_rot: 手部旋转参数 (T, 3)
        hand_transl: 手部平移参数 (T, 3)
        hand_betas: 手部形状参数 (1, 10)
        mano_layer: MANO模型层

    Returns:
        关节位置 (T, 21, 3) - 21个关节的3D坐标
    """
    import torch

    is_numpy_input = isinstance(hand_rot, np.ndarray)
    T = hand_rot.shape[0]

    if is_numpy_input:
        tensor_hand_rot = torch.from_numpy(hand_rot).float()
        tensor_hand_transl = torch.from_numpy(hand_transl).float()
        tensor_hand_pca = torch.from_numpy(hand_pca).float()
        tensor_hand_betas = torch.from_numpy(hand_betas).float()
    else:
        tensor_hand_rot = hand_rot
        tensor_hand_transl = hand_transl
        tensor_hand_pca = hand_pca
        tensor_hand_betas = hand_betas

    tensor_hand_rot_pca = torch.cat([tensor_hand_rot, tensor_hand_pca], dim=-1)
    if tensor_hand_betas.shape[0] != T:
        tensor_hand_betas = tensor_hand_betas.expand(T, -1)

    # 获取MANO输出
    mano_output = mano_layer(tensor_hand_rot_pca, tensor_hand_betas)
    joints = mano_output.joints  # (T, 21, 3)

    # 添加平移
    joints += tensor_hand_transl[:, None]

    return joints.numpy().astype(np.float32) if is_numpy_input else joints

def get_hand_joint_connections():
    """
    定义手部关节的连接关系

    Returns:
        连接列表，每个元素是(joint1_idx, joint2_idx)
    """
    # MANO关节索引定义：
    # 0: 手腕, 1-4: 拇指, 5-8: 食指, 9-12: 中指, 13-16: 无名指, 17-20: 小指
    connections = [
        # 手腕到每个手指的第一个关节
        (0, 1),   # 手腕到拇指
        (0, 5),   # 手腕到食指
        (0, 9),   # 手腕到中指
        (0, 13),  # 手腕到无名指
        (0, 17),  # 手腕到小指

        # 拇指链
        (1, 2), (2, 3), (3, 4),

        # 食指链
        (5, 6), (6, 7), (7, 8),

        # 中指链
        (9, 10), (10, 11), (11, 12),

        # 无名指链
        (13, 14), (14, 15), (15, 16),

        # 小指链
        (17, 18), (18, 19), (19, 20),

        # 手指间的连接（手掌部分）
        (5, 9),   # 食指到中指
        (9, 13),  # 中指到无名指
        (13, 17), # 无名指到小指
    ]

    return connections



def visualize_temporal_point_clouds(data, save_path=None, density_factor=3, use_time_colors=True, frame_skip=1, start_alpha=0.25, end_alpha=1.0):
    """
    可视化所有时刻的手和物体点云在一张图中

    Args:
        data: 数据字典
        save_path: 保存路径
        density_factor: 手部点云密度倍数
        use_time_colors: 是否使用时间渐变色
        frame_skip: 跳帧间隔，每隔多少帧渲染一次（默认1，即每帧都渲染）
        start_alpha: 早期帧的透明度（0.0-1.0）
        end_alpha: 后期帧的透明度（0.0-1.0）
    """
    print("开始生成点云...")

    # 提取数据
    hand_pca = data['gt_hand_pca']
    hand_rot = data['gt_hand_rot']
    hand_transl = data['gt_hand_transl']
    hand_betas = data['hand_betas']

    obj_rot = data['gt_obj_rot']
    obj_transl = data['gt_obj_transl']
    default_obj_pcd = data['default_obj_pcd']

    # 检查有效性掩码
    if 'hand_valid_mask' in data:
        hand_valid = data['hand_valid_mask']
    else:
        hand_valid = np.ones(len(hand_pca), dtype=bool)

    if 'obj_valid_mask' in data:
        obj_valid = data['obj_valid_mask']
    else:
        obj_valid = np.ones(len(obj_rot), dtype=bool)

    # 选择两者都有效的帧
    valid_both = hand_valid & obj_valid
    all_valid_indices = np.where(valid_both)[0]

    # 应用跳帧
    valid_indices = all_valid_indices[::frame_skip]

    print(f"总帧数: {len(hand_pca)}, 两者都有效的帧数: {len(all_valid_indices)}, 跳帧后渲染帧数: {len(valid_indices)} (每{frame_skip}帧渲染一次)")

    if len(valid_indices) == 0:
        print("没有有效的帧可以可视化")
        return

    # 生成MANO层和点云
    mano_layer = get_mano_layer()

    # 生成密集的手部点云
    print("生成手部点云...")
    dense_hand_pcds = generate_dense_hand_pcd(
        hand_pca[valid_indices],
        hand_rot[valid_indices],
        hand_transl[valid_indices],
        hand_betas,
        mano_layer,
        density_factor
    )

    # 生成物体点云
    print("生成物体点云...")
    obj_pcds = generate_object_pcd(
        obj_transl[valid_indices],
        obj_rot[valid_indices],
        default_obj_pcd
    )

    # 创建Open3D可视化器
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name="Hand-Object Point Cloud Sequence", width=1200, height=800)

    # 合并所有帧的点云
    all_hand_points = []
    all_hand_colors = []
    all_obj_points = []
    all_obj_colors = []

    # 创建带透明度的时间渐变色（更明显的对比）
    if use_time_colors:
        hand_time_colors = create_time_gradient_colors_with_transparency(
            len(valid_indices),
            start_color=[0.0, 0.2, 0.8],  # 深蓝色作为基础色
            end_color=[0.0, 0.0, 0.3],    # 很深的蓝色（接近黑蓝）
            start_alpha=start_alpha,       # 早期帧透明度
            end_alpha=end_alpha            # 后期帧透明度
        )
        obj_time_colors = create_time_gradient_colors_with_transparency(
            len(valid_indices),
            start_color=[0.9, 0.4, 0.1],  # 橙色作为基础色
            end_color=[0.6, 0.2, 0.0],    # 很深的橙色（接近棕色）
            start_alpha=start_alpha,       # 早期帧透明度
            end_alpha=end_alpha            # 后期帧透明度
        )
    else:
        hand_time_colors = np.tile([0, 0, 1], (len(valid_indices), 1))  # 蓝色
        obj_time_colors = np.tile([1, 0.5, 0], (len(valid_indices), 1))  # 橙色

    print("合并所有时刻的点云...")
    for i, frame_idx in enumerate(valid_indices):
        # 手部点云
        hand_points = dense_hand_pcds[i]
        hand_colors = np.tile(hand_time_colors[i], (len(hand_points), 1))
        all_hand_points.append(hand_points)
        all_hand_colors.append(hand_colors)

        # 物体点云
        obj_points = obj_pcds[i]
        obj_colors = np.tile(obj_time_colors[i], (len(obj_points), 1))
        all_obj_points.append(obj_points)
        all_obj_colors.append(obj_colors)

    # 合并所有点云
    combined_hand_points = np.vstack(all_hand_points)
    combined_hand_colors = np.vstack(all_hand_colors)
    combined_obj_points = np.vstack(all_obj_points)
    combined_obj_colors = np.vstack(all_obj_colors)

    print(f"手部总点数: {len(combined_hand_points)}")
    print(f"物体总点数: {len(combined_obj_points)}")

    # 创建手部点云对象
    hand_pcd = o3d.geometry.PointCloud()
    hand_pcd.points = o3d.utility.Vector3dVector(combined_hand_points)
    hand_pcd.colors = o3d.utility.Vector3dVector(combined_hand_colors)

    # 创建物体点云对象
    obj_pcd = o3d.geometry.PointCloud()
    obj_pcd.points = o3d.utility.Vector3dVector(combined_obj_points)
    obj_pcd.colors = o3d.utility.Vector3dVector(combined_obj_colors)

    # 添加到可视化器
    vis.add_geometry(hand_pcd)
    vis.add_geometry(obj_pcd)

    # 设置渲染选项
    render_option = vis.get_render_option()
    render_option.point_size = 2.0  # 调整点的大小
    render_option.background_color = np.array([1, 1, 1])  # 白色背景

    # 设置视角
    ctr = vis.get_view_control()
    ctr.set_front([0, 0, -1])
    ctr.set_lookat([0, 0, 0])
    ctr.set_up([0, -1, 0])

    print("显示可视化窗口...")
    print("提示: ")
    print("- 使用鼠标拖拽旋转视角")
    print("- 使用滚轮缩放")
    print("- 按Q键或关闭窗口退出")

    # 运行可视化
    vis.run()

    # 如果需要保存
    if save_path:
        print(f"保存图像到: {save_path}")
        vis.capture_screen_image(save_path)

    vis.destroy_window()

def visualize_single_mode(data, mode='hand', save_path=None, density_factor=3, use_time_colors=True, frame_skip=1, start_alpha=0.25, end_alpha=1.0):
    """
    可视化单一模式（仅手或仅物体）的所有时刻点云

    Args:
        data: 数据字典
        mode: 'hand' 或 'object'
        save_path: 保存路径
        density_factor: 手部点云密度倍数
        use_time_colors: 是否使用时间渐变色
        frame_skip: 跳帧间隔，每隔多少帧渲染一次（默认1，即每帧都渲染）
        start_alpha: 早期帧的透明度（0.0-1.0）
        end_alpha: 后期帧的透明度（0.0-1.0）
    """
    print(f"开始生成{mode}点云...")

    # 提取数据
    if mode == 'hand':
        hand_pca = data['gt_hand_pca']
        hand_rot = data['gt_hand_rot']
        hand_transl = data['gt_hand_transl']
        hand_betas = data['hand_betas']

        if 'hand_valid_mask' in data:
            valid_mask = data['hand_valid_mask']
        else:
            valid_mask = np.ones(len(hand_pca), dtype=bool)

        all_valid_indices = np.where(valid_mask)[0]
        valid_indices = all_valid_indices[::frame_skip]

        # 生成密集的手部点云
        mano_layer = get_mano_layer()
        dense_hand_pcds = generate_dense_hand_pcd(
            hand_pca[valid_indices],
            hand_rot[valid_indices],
            hand_transl[valid_indices],
            hand_betas,
            mano_layer,
            density_factor
        )

        # 合并所有帧的点云
        all_points = []
        all_colors = []

        # 创建带透明度的时间渐变色（更明显的对比）
        if use_time_colors:
            time_colors = create_time_gradient_colors_with_transparency(
                len(valid_indices),
                start_color=[0.0, 0.2, 0.8],  # 深蓝色作为基础色
                end_color=[0.0, 0.0, 0.3],    # 很深的蓝色（接近黑蓝）
                start_alpha=start_alpha,       # 早期帧透明度
                end_alpha=end_alpha            # 后期帧透明度
            )
        else:
            time_colors = np.tile([0, 0, 1], (len(valid_indices), 1))  # 蓝色

        for i in range(len(valid_indices)):
            points = dense_hand_pcds[i]
            colors = np.tile(time_colors[i], (len(points), 1))
            all_points.append(points)
            all_colors.append(colors)

        title = "Hand Point Cloud Sequence"

    else:  # object
        obj_rot = data['gt_obj_rot']
        obj_transl = data['gt_obj_transl']
        default_obj_pcd = data['default_obj_pcd']

        if 'obj_valid_mask' in data:
            valid_mask = data['obj_valid_mask']
        else:
            valid_mask = np.ones(len(obj_rot), dtype=bool)

        all_valid_indices = np.where(valid_mask)[0]
        valid_indices = all_valid_indices[::frame_skip]

        # 生成物体点云
        obj_pcds = generate_object_pcd(
            obj_transl[valid_indices],
            obj_rot[valid_indices],
            default_obj_pcd
        )

        # 合并所有帧的点云
        all_points = []
        all_colors = []

        # 创建带透明度的时间渐变色（更明显的对比）
        if use_time_colors:
            time_colors = create_time_gradient_colors_with_transparency(
                len(valid_indices),
                start_color=[0.9, 0.4, 0.1],  # 橙色作为基础色
                end_color=[0.6, 0.2, 0.0],    # 很深的橙色（接近棕色）
                start_alpha=start_alpha,       # 早期帧透明度
                end_alpha=end_alpha            # 后期帧透明度
            )
        else:
            time_colors = np.tile([1, 0.5, 0], (len(valid_indices), 1))  # 橙色

        for i in range(len(valid_indices)):
            points = obj_pcds[i]
            colors = np.tile(time_colors[i], (len(points), 1))
            all_points.append(points)
            all_colors.append(colors)

        title = "Object Point Cloud Sequence"

    print(f"总有效帧数: {len(all_valid_indices)}, 跳帧后渲染帧数: {len(valid_indices)} (每{frame_skip}帧渲染一次)")

    if len(valid_indices) == 0:
        print("没有有效的帧可以可视化")
        return

    # 合并所有点云
    combined_points = np.vstack(all_points)
    combined_colors = np.vstack(all_colors)

    print(f"总点数: {len(combined_points)}")

    # 创建Open3D可视化器
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name=title, width=1200, height=800)

    # 创建点云对象
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(combined_points)
    pcd.colors = o3d.utility.Vector3dVector(combined_colors)

    # 添加到可视化器
    vis.add_geometry(pcd)

    # 设置渲染选项
    render_option = vis.get_render_option()
    render_option.point_size = 2.0
    render_option.background_color = np.array([1, 1, 1])  # 白色背景

    # 设置视角
    ctr = vis.get_view_control()
    ctr.set_front([0, 0, -1])
    ctr.set_lookat([0, 0, 0])
    ctr.set_up([0, -1, 0])

    print("显示可视化窗口...")
    print("提示: ")
    print("- 使用鼠标拖拽旋转视角")
    print("- 使用滚轮缩放")
    print("- 按Q键或关闭窗口退出")

    # 运行可视化
    vis.run()

    # 如果需要保存
    if save_path:
        if mode == 'hand':
            save_path = save_path.replace('.png', '_hand_temporal.png')
        else:
            save_path = save_path.replace('.png', '_object_temporal.png')
        print(f"保存图像到: {save_path}")
        vis.capture_screen_image(save_path)

    vis.destroy_window()

def visualize_single_frame(data, frame_number, mode='combined', save_path=None, density_factor=3, color_mode='uniform', gradient_intensity=2.0, manual_z_range=None, skeleton_mode=False, num_clusters=32, cluster_radius=0.05):
    """
    可视化指定帧号的手和物体点云或骨架

    Args:
        data: 数据字典
        frame_number: 要可视化的帧号（从0开始）
        mode: 可视化模式 ('hand', 'object', 'combined')
        save_path: 保存路径
        density_factor: 手部点云密度倍数（仅非骨架模式）
        color_mode: 颜色模式 ('uniform', 'gradient', 'rainbow', 'cluster')（仅非骨架模式）
        gradient_intensity: 渐变强度（0.1-3.0），值越大渐变越明显，仅gradient模式有效
        manual_z_range: 手动指定的Z轴范围 (min_z, max_z)
        skeleton_mode: 是否使用骨架模式（手部显示关节连接，物体显示坐标轴）
        num_clusters: 聚类中心数量（仅cluster模式有效）
        cluster_radius: 聚类查询半径（仅cluster模式有效）
    """
    print(f"可视化第 {frame_number} 帧...")

    # 提取数据
    hand_pca = data['gt_hand_pca']
    hand_rot = data['gt_hand_rot']
    hand_transl = data['gt_hand_transl']
    hand_betas = data['hand_betas']

    obj_rot = data['gt_obj_rot']
    obj_transl = data['gt_obj_transl']
    default_obj_pcd = data['default_obj_pcd']

    # 检查帧号是否有效
    total_frames = len(hand_pca)
    if frame_number < 0 or frame_number >= total_frames:
        print(f"错误：帧号 {frame_number} 超出范围 [0, {total_frames-1}]")
        return

    # 检查有效性掩码
    if 'hand_valid_mask' in data:
        hand_valid = data['hand_valid_mask']
    else:
        hand_valid = np.ones(len(hand_pca), dtype=bool)

    if 'obj_valid_mask' in data:
        obj_valid = data['obj_valid_mask']
    else:
        obj_valid = np.ones(len(obj_rot), dtype=bool)

    # 检查指定帧是否有效
    if not hand_valid[frame_number]:
        print(f"警告：第 {frame_number} 帧的手部数据无效")
    if not obj_valid[frame_number]:
        print(f"警告：第 {frame_number} 帧的物体数据无效")

    # 生成MANO层
    mano_layer = get_mano_layer()

    # 根据模式生成对应的数据
    hand_points = np.array([]).reshape(0, 3)
    obj_points = np.array([]).reshape(0, 3)
    hand_joints = None
    obj_center = None

    if mode in ['hand', 'combined']:
        if skeleton_mode:
            # 骨架模式：生成手部关节
            print("生成手部关节骨架...")
            if hand_valid[frame_number]:
                frame_hand_pca = hand_pca[frame_number:frame_number+1]
                frame_hand_rot = hand_rot[frame_number:frame_number+1]
                frame_hand_transl = hand_transl[frame_number:frame_number+1]

                # 获取关节位置
                joints = get_mano_joint_positions(
                    frame_hand_pca, frame_hand_rot, frame_hand_transl,
                    hand_betas, mano_layer
                )
                hand_joints = joints[0]  # (21, 3)
                print(f"手部关节数: {len(hand_joints)}")
            else:
                print(f"警告：第 {frame_number} 帧的手部数据无效")
        else:
            # 点云模式：生成手部点云
            print("生成手部点云...")
            if hand_valid[frame_number]:
                frame_hand_pca = hand_pca[frame_number:frame_number+1]
                frame_hand_rot = hand_rot[frame_number:frame_number+1]
                frame_hand_transl = hand_transl[frame_number:frame_number+1]

                # 生成密集的手部点云
                dense_hand_pcds = generate_dense_hand_pcd(
                    frame_hand_pca, frame_hand_rot, frame_hand_transl,
                    hand_betas, mano_layer, density_factor
                )
                hand_points = dense_hand_pcds[0]
                print(f"手部点数: {len(hand_points)}")
            else:
                print(f"警告：第 {frame_number} 帧的手部数据无效")

    if mode in ['object', 'combined']:
        if skeleton_mode:
            # 骨架模式：获取物体中心位置
            print("获取物体中心坐标...")
            if obj_valid[frame_number]:
                obj_center = obj_transl[frame_number]
                print(f"物体中心: [{obj_center[0]:.3f}, {obj_center[1]:.3f}, {obj_center[2]:.3f}]")
            else:
                print(f"警告：第 {frame_number} 帧的物体数据无效")
        else:
            # 点云模式：生成物体点云
            print("生成物体点云...")
            if obj_valid[frame_number]:
                frame_obj_rot = obj_rot[frame_number:frame_number+1]
                frame_obj_transl = obj_transl[frame_number:frame_number+1]

                obj_pcds = generate_object_pcd(frame_obj_transl, frame_obj_rot, default_obj_pcd)
                obj_points = obj_pcds[0]
                print(f"物体点数: {len(obj_points)}")
            else:
                print(f"警告：第 {frame_number} 帧的物体数据无效")

    # 创建窗口标题
    mode_names = {'hand': 'Hand', 'object': 'Object', 'combined': 'Hand-Object'}
    viz_type = "Skeleton" if skeleton_mode else "Point Cloud"
    window_title = f"Frame {frame_number} - {mode_names[mode]} {viz_type}"

    # 创建Open3D可视化器
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name=window_title, width=1200, height=800)

    if skeleton_mode:
        # 骨架模式：绘制关节和坐标轴

        # 绘制手部关节骨架
        if hand_joints is not None and len(hand_joints) > 0:
            print("绘制手部关节骨架...")

            # 创建关节点（更小的球体）
            joint_spheres = []
            for i, joint_pos in enumerate(hand_joints):
                sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.004)  # 减小球体半径
                sphere.translate(joint_pos)
                sphere.paint_uniform_color([1.0, 0.8, 0.0])  # 金黄色关节点
                vis.add_geometry(sphere)

            # 创建关节连接线
            connections = get_hand_joint_connections()
            line_points = []
            line_indices = []

            for i, (joint1, joint2) in enumerate(connections):
                if joint1 < len(hand_joints) and joint2 < len(hand_joints):
                    line_points.extend([hand_joints[joint1], hand_joints[joint2]])
                    line_indices.append([2*i, 2*i+1])

            if line_points:
                # 使用圆柱体代替线段来获得更粗的连接线
                cylinder_radius = 0.002  # 圆柱体半径，控制线的粗细
                for i, (joint1, joint2) in enumerate(connections):
                    if joint1 < len(hand_joints) and joint2 < len(hand_joints):
                        start_pos = hand_joints[joint1]
                        end_pos = hand_joints[joint2]

                        # 计算圆柱体的长度和方向
                        direction = end_pos - start_pos
                        length = np.linalg.norm(direction)

                        if length > 0:
                            # 创建圆柱体
                            cylinder = o3d.geometry.TriangleMesh.create_cylinder(radius=cylinder_radius, height=length)

                            # 计算旋转矩阵，将圆柱体的Z轴对齐到连接方向
                            z_axis = np.array([0, 0, 1])
                            direction_normalized = direction / length

                            # 如果方向向量和Z轴平行，不需要旋转
                            if np.allclose(direction_normalized, z_axis):
                                rotation_matrix = np.eye(3)
                            elif np.allclose(direction_normalized, -z_axis):
                                rotation_matrix = np.array([[-1, 0, 0], [0, -1, 0], [0, 0, -1]])
                            else:
                                # 计算旋转轴和角度
                                axis = np.cross(z_axis, direction_normalized)
                                axis = axis / np.linalg.norm(axis)
                                angle = np.arccos(np.dot(z_axis, direction_normalized))

                                # 构建旋转矩阵
                                cos_angle = np.cos(angle)
                                sin_angle = np.sin(angle)
                                ux, uy, uz = axis

                                rotation_matrix = np.array([
                                    [cos_angle + ux*ux*(1-cos_angle), ux*uy*(1-cos_angle) - uz*sin_angle, ux*uz*(1-cos_angle) + uy*sin_angle],
                                    [uy*ux*(1-cos_angle) + uz*sin_angle, cos_angle + uy*uy*(1-cos_angle), uy*uz*(1-cos_angle) - ux*sin_angle],
                                    [uz*ux*(1-cos_angle) - uy*sin_angle, uz*uy*(1-cos_angle) + ux*sin_angle, cos_angle + uz*uz*(1-cos_angle)]
                                ])

                            # 应用旋转
                            cylinder.rotate(rotation_matrix)

                            # 移动到正确位置（圆柱体中心）
                            center_pos = (start_pos + end_pos) / 2
                            cylinder.translate(center_pos)

                            # 设置颜色
                            cylinder.paint_uniform_color([1.0, 0.6, 0.0])  # 橙色连接线
                            vis.add_geometry(cylinder)

        # 绘制物体坐标轴
        if obj_center is not None:
            print("绘制物体坐标轴...")

            # 计算合适的坐标轴长度
            if hand_joints is not None and len(hand_joints) > 0:
                # 根据手部尺寸确定坐标轴长度
                hand_size = np.max(hand_joints, axis=0) - np.min(hand_joints, axis=0)
                axis_scale = np.mean(hand_size) * 0.5
            else:
                axis_scale = 0.05  # 默认5cm

            # 创建坐标轴箭头
            arrow_colors = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]  # XYZ对应红绿蓝
            arrow_directions = [
                np.array([1, 0, 0]),  # X轴方向
                np.array([0, 1, 0]),  # Y轴方向
                np.array([0, 0, 1])   # Z轴方向
            ]

            cylinder_radius = axis_scale * 0.05  # 箭头杆的半径
            cone_radius = axis_scale * 0.1       # 箭头头部的半径
            cylinder_height = axis_scale * 0.7   # 箭头杆的长度
            cone_height = axis_scale * 0.3       # 箭头头部的长度

            for i, (direction, color) in enumerate(zip(arrow_directions, arrow_colors)):
                # 创建箭头杆（圆柱体）
                cylinder = o3d.geometry.TriangleMesh.create_cylinder(radius=cylinder_radius, height=cylinder_height)

                # 创建箭头头部（圆锥）
                cone = o3d.geometry.TriangleMesh.create_cone(radius=cone_radius, height=cone_height)

                # 如果不是Z轴方向，需要旋转
                if i == 0:  # X轴
                    # 将Z轴旋转到X轴
                    rotation_matrix = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])
                    cylinder.rotate(rotation_matrix)
                    cone.rotate(rotation_matrix)
                elif i == 1:  # Y轴
                    # 将Z轴旋转到Y轴
                    rotation_matrix = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])
                    cylinder.rotate(rotation_matrix)
                    cone.rotate(rotation_matrix)
                # Z轴不需要旋转

                # 定位圆柱体（箭头杆）
                cylinder_center = obj_center + direction * (cylinder_height / 2)
                cylinder.translate(cylinder_center)

                # 定位圆锥（箭头头部）
                cone_center = obj_center + direction * (cylinder_height + cone_height / 2)
                cone.translate(cone_center)

                # 设置颜色
                cylinder.paint_uniform_color(color)
                cone.paint_uniform_color(color)

                # 添加到可视化器
                vis.add_geometry(cylinder)
                vis.add_geometry(cone)

    else:
        # 点云模式：原有的点云可视化逻辑

        # 如果使用渐变色、彩虹色或聚类色，先计算全局Z轴范围
        global_z_range = None
        if color_mode in ['gradient', 'rainbow', 'cluster']:
            if manual_z_range is not None:
                # 使用手动指定的Z轴范围
                global_z_range = manual_z_range
                print(f"使用手动指定的Z轴范围: [{global_z_range[0]:.3f}, {global_z_range[1]:.3f}] (范围: {global_z_range[1] - global_z_range[0]:.3f})")
            else:
                # 自动计算全局Z轴范围
                all_z_coords = []
                if len(hand_points) > 0:
                    all_z_coords.append(hand_points[:, 2])
                if len(obj_points) > 0:
                    all_z_coords.append(obj_points[:, 2])

                if all_z_coords:
                    all_z = np.concatenate(all_z_coords)
                    global_z_min = all_z.min()
                    global_z_max = all_z.max()
                    global_z_range = (global_z_min, global_z_max)
                    print(f"自动计算的全局Z轴范围: [{global_z_min:.3f}, {global_z_max:.3f}] (范围: {global_z_max - global_z_min:.3f})")

                    # 如果Z轴范围太小，扩展范围以增强渐变效果
                    if (global_z_max - global_z_min) < 0.01:
                        center_z = (global_z_max + global_z_min) / 2
                        expanded_range = 0.05  # 扩展到5cm范围
                        global_z_range = (center_z - expanded_range/2, center_z + expanded_range/2)
                        print(f"Z轴范围太小，扩展到: [{global_z_range[0]:.3f}, {global_z_range[1]:.3f}]")

        # 创建手部点云对象（蓝色或渐变色）
        if len(hand_points) > 0:
            hand_pcd = o3d.geometry.PointCloud()
            hand_pcd.points = o3d.utility.Vector3dVector(hand_points)

            if color_mode == 'gradient':
                # 使用基于全局Z轴范围的渐变蓝色
                hand_colors = create_gradient_colors_by_dimension(
                    hand_points, base_color=[0.0, 0.3, 1.0], dim=2, reverse=False,
                    intensity=gradient_intensity, global_range=global_z_range
                )
                hand_z_min, hand_z_max = hand_points[:, 2].min(), hand_points[:, 2].max()
                print(f"手部Z轴范围: [{hand_z_min:.3f}, {hand_z_max:.3f}] (范围: {hand_z_max - hand_z_min:.3f})")
            elif color_mode == 'rainbow':
                # 使用基于全局Z轴范围的彩虹色
                hand_colors = create_rainbow_colors_by_dimension(
                    hand_points, dim=2, reverse=False, global_range=global_z_range
                )
                hand_z_min, hand_z_max = hand_points[:, 2].min(), hand_points[:, 2].max()
                print(f"手部Z轴范围: [{hand_z_min:.3f}, {hand_z_max:.3f}] (范围: {hand_z_max - hand_z_min:.3f}) - 彩虹色")
            elif color_mode == 'cluster':
                # 使用聚类彩虹色
                hand_colors = create_cluster_rainbow_colors(
                    hand_points, num_clusters=num_clusters, radius=cluster_radius
                )
                print(f"手部聚类彩虹色：{num_clusters}个聚类中心，半径{cluster_radius}")
            else:  # uniform
                # 使用统一蓝色
                hand_colors = np.tile([0.0, 0.2, 0.8], (len(hand_points), 1))

            hand_pcd.colors = o3d.utility.Vector3dVector(hand_colors)
            vis.add_geometry(hand_pcd)

        # 创建物体点云对象（橙色或渐变色）
        if len(obj_points) > 0:
            obj_pcd = o3d.geometry.PointCloud()
            obj_pcd.points = o3d.utility.Vector3dVector(obj_points)

            if color_mode == 'gradient':
                # 使用基于全局Z轴范围的渐变橙色
                obj_colors = create_gradient_colors_by_dimension(
                    obj_points, base_color=[1.0, 0.5, 0.0], dim=2, reverse=False,
                    intensity=gradient_intensity, global_range=global_z_range
                )
                obj_z_min, obj_z_max = obj_points[:, 2].min(), obj_points[:, 2].max()
                print(f"物体Z轴范围: [{obj_z_min:.3f}, {obj_z_max:.3f}] (范围: {obj_z_max - obj_z_min:.3f})")
            elif color_mode == 'rainbow':
                # 使用基于全局Z轴范围的彩虹色
                obj_colors = create_rainbow_colors_by_dimension(
                    obj_points, dim=2, reverse=False, global_range=global_z_range
                )
                obj_z_min, obj_z_max = obj_points[:, 2].min(), obj_points[:, 2].max()
                print(f"物体Z轴范围: [{obj_z_min:.3f}, {obj_z_max:.3f}] (范围: {obj_z_max - obj_z_min:.3f}) - 彩虹色")
            elif color_mode == 'cluster':
                # 使用聚类彩虹色
                obj_colors = create_cluster_rainbow_colors(
                    obj_points, num_clusters=num_clusters, radius=cluster_radius
                )
                print(f"物体聚类彩虹色：{num_clusters}个聚类中心，半径{cluster_radius}")
            else:  # uniform
                # 使用统一橙色
                obj_colors = np.tile([0.9, 0.4, 0.1], (len(obj_points), 1))

            obj_pcd.colors = o3d.utility.Vector3dVector(obj_colors)
            vis.add_geometry(obj_pcd)

    # 如果没有有效数据，显示警告
    if skeleton_mode:
        if hand_joints is None and obj_center is None:
            print(f"警告：第 {frame_number} 帧没有有效的 {mode} 数据可显示")
    else:
        if len(hand_points) == 0 and len(obj_points) == 0:
            print(f"警告：第 {frame_number} 帧没有有效的 {mode} 数据可显示")

    # 设置渲染选项
    render_option = vis.get_render_option()
    render_option.point_size = 3.0  # 单帧显示时用更大的点
    render_option.background_color = np.array([1, 1, 1])  # 白色背景

    # 设置视角
    ctr = vis.get_view_control()
    ctr.set_front([0, 0, -1])
    ctr.set_lookat([0, 0, 0])
    ctr.set_up([0, -1, 0])

    print("显示可视化窗口...")
    print("提示: ")
    print("- 使用鼠标拖拽旋转视角")
    print("- 使用滚轮缩放")
    print("- 按Q键或关闭窗口退出")

    # 运行可视化
    vis.run()

    # 如果需要保存
    if save_path:
        if skeleton_mode:
            suffix = "_skeleton"
        else:
            suffix = f"_{color_mode}" if color_mode != 'uniform' else ""

        if mode == 'combined':
            frame_save_path = save_path.replace('.png', f'_frame_{frame_number}{suffix}.png')
        else:
            frame_save_path = save_path.replace('.png', f'_frame_{frame_number}_{mode}{suffix}.png')
        print(f"保存图像到: {frame_save_path}")
        vis.capture_screen_image(frame_save_path)

    vis.destroy_window()

def main():
    parser = argparse.ArgumentParser(description='使用Open3D可视化手-物体点云：支持时间序列可视化和单帧可视化，支持统一色/渐变色/彩虹色，支持骨架模式')
    parser.add_argument('--data-path', '-d',
                       default='data/extracted_gt_data/dexycb/20200709-subject-01/20200709_151335/836212060125/hoipt.npy',
                       help='hoipt.npy文件路径')
    parser.add_argument('--save-path', '-s',
                       default='temporal_visualization.png',
                       help='保存图像的路径')
    parser.add_argument('--density-factor', '-df', type=int, default=3,
                       help='手部点云密度倍数（默认3）')
    parser.add_argument('--frame-skip', '-fs', type=int, default=5,
                       help='跳帧间隔，每隔多少帧渲染一次（默认5）')
    parser.add_argument('--start-alpha', '-sa', type=float, default=0.25,
                       help='早期帧的透明度（0.0-1.0，0为完全透明，默认0.25）')
    parser.add_argument('--end-alpha', '-ea', type=float, default=1.0,
                       help='后期帧的透明度（0.0-1.0，1为完全不透明，默认1.0）')
    parser.add_argument('--frame-number', '-fn', type=int, default=None,
                       help='指定要可视化的帧号（从0开始，如果指定则只显示该帧）')
    parser.add_argument('--color-mode', '-cm', choices=['uniform', 'gradient', 'rainbow', 'cluster'],
                       default='uniform',
                       help='颜色模式：uniform=统一颜色，gradient=渐变色，rainbow=彩虹色，cluster=聚类彩虹色（仅对单帧可视化有效）')
    parser.add_argument('--use-gradient', '-g', action='store_true',
                       help='[已弃用] 使用渐变色，等同于 --color-mode gradient')
    parser.add_argument('--gradient-intensity', '-gi', type=float, default=2.0,
                       help='渐变强度（0.1-3.0），值越大渐变越明显（默认2.0，仅gradient模式有效）')
    parser.add_argument('--z-range', '-zr', type=str, default=None,
                       help='手动指定Z轴范围，格式为"min,max"，例如"-0.1,0.1"（gradient和rainbow模式有效）')
    parser.add_argument('--num-clusters', '-nc', type=int, default=32,
                       help='聚类中心数量（仅cluster模式有效，默认32）')
    parser.add_argument('--cluster-radius', '-cr', type=float, default=0.05,
                       help='聚类查询半径（仅cluster模式有效，默认0.05）')
    parser.add_argument('--skeleton-mode', '-sk', action='store_true',
                       help='使用骨架模式：手部显示关节和连接，物体显示坐标轴（仅对单帧可视化有效）')
    parser.add_argument('--mode', '-m', choices=['hand', 'object', 'combined'],
                       default='combined',
                       help='可视化模式：hand=仅手部，object=仅物体，combined=手物体组合')
    parser.add_argument('--no-time-colors', action='store_true',
                       help='不使用时间渐变色，使用统一颜色')

    args = parser.parse_args()

    # 处理兼容性：如果使用了旧的 --use-gradient 参数
    if args.use_gradient:
        if args.color_mode == 'uniform':  # 如果没有明确指定其他颜色模式
            args.color_mode = 'gradient'
            print("注意：--use-gradient 参数已弃用，请使用 --color-mode gradient")
        else:
            print("警告：同时指定了 --use-gradient 和 --color-mode，将使用 --color-mode 的值")

    # 验证透明度参数
    if not (0.0 <= args.start_alpha <= 1.0):
        print(f"错误：起始透明度必须在0.0-1.0范围内，当前值: {args.start_alpha}")
        return
    if not (0.0 <= args.end_alpha <= 1.0):
        print(f"错误：结束透明度必须在0.0-1.0范围内，当前值: {args.end_alpha}")
        return

    # 验证渐变强度参数
    if not (0.1 <= args.gradient_intensity <= 3.0):
        print(f"错误：渐变强度必须在0.1-3.0范围内，当前值: {args.gradient_intensity}")
        return

    # 解析Z轴范围参数
    manual_z_range = None
    if args.z_range is not None:
        try:
            z_parts = args.z_range.split(',')
            if len(z_parts) != 2:
                raise ValueError("格式错误")
            z_min = float(z_parts[0].strip())
            z_max = float(z_parts[1].strip())
            if z_min >= z_max:
                raise ValueError("最小值必须小于最大值")
            manual_z_range = (z_min, z_max)
            print(f"使用手动Z轴范围: [{z_min:.3f}, {z_max:.3f}]")
        except ValueError as e:
            print(f"错误：Z轴范围格式错误: {args.z_range}，应为'min,max'格式，例如'-0.1,0.1'")
            return

    # 检查数据文件是否存在
    if not os.path.exists(args.data_path):
        print(f"错误：数据文件不存在: {args.data_path}")
        return

    print(f"加载数据从: {args.data_path}")

    # 加载数据
    try:
        data = load_npy_data(args.data_path)
        print("数据加载成功！")
        print(f"数据键: {list(data.keys())}")
        print(f"手部位姿形状: {data['gt_hand_rot'].shape}")
        print(f"物体位姿形状: {data['gt_obj_rot'].shape}")
        print(f"默认物体点云形状: {data['default_obj_pcd'].shape}")

        # 检查并打印有效性掩码信息
        if 'hand_valid_mask' in data:
            print(f"手部有效掩码: {np.sum(data['hand_valid_mask'])}/{len(data['hand_valid_mask'])} 帧")
        else:
            print(f"手部有效掩码: 未找到，假设所有 {len(data['gt_hand_rot'])} 帧都有效")

        if 'obj_valid_mask' in data:
            print(f"物体有效掩码: {np.sum(data['obj_valid_mask'])}/{len(data['obj_valid_mask'])} 帧")
        else:
            print(f"物体有效掩码: 未找到，假设所有 {len(data['gt_obj_rot'])} 帧都有效")

    except Exception as e:
        print(f"错误：无法加载数据: {e}")
        return

    use_time_colors = not args.no_time_colors

    # 检查参数的有效性
    if args.color_mode != 'uniform' and args.frame_number is None:
        print(f"注意：--color-mode {args.color_mode} 仅在单帧模式下有效（需要同时指定 --frame-number），将被忽略")

    if args.skeleton_mode and args.frame_number is None:
        print("注意：--skeleton-mode 仅在单帧模式下有效（需要同时指定 --frame-number），将被忽略")

    # 根据是否指定帧号来决定可视化模式
    if args.frame_number is not None:
        # 单帧可视化模式
        mode_names = {'hand': '手部', 'object': '物体', 'combined': '手物体'}

        if args.skeleton_mode:
            viz_text = "骨架"
            detail_text = ""
        else:
            viz_text = "点云"
            color_names = {'uniform': '统一颜色', 'gradient': f'渐变色（强度{args.gradient_intensity}）', 'rainbow': '彩虹色', 'cluster': f'聚类彩虹色（{args.num_clusters}个聚类）'}
            color_text = f"，{color_names[args.color_mode]}" if args.color_mode != 'uniform' else ""
            detail_text = f"（密度倍数: {args.density_factor}{color_text}）"

        print(f"\n可视化第 {args.frame_number} 帧的{mode_names[args.mode]}{viz_text}{detail_text}...")
        visualize_single_frame(data, args.frame_number, args.mode, args.save_path, args.density_factor, args.color_mode, args.gradient_intensity, manual_z_range, args.skeleton_mode, args.num_clusters, args.cluster_radius)
    else:
        # 时间序列可视化模式
        if args.mode == 'combined':
            print(f"\n生成手物体组合时间序列点云（密度倍数: {args.density_factor}, 跳帧间隔: {args.frame_skip}, 透明度: {args.start_alpha}-{args.end_alpha}）...")
            visualize_temporal_point_clouds(data, args.save_path, args.density_factor, use_time_colors, args.frame_skip, args.start_alpha, args.end_alpha)
        else:
            print(f"\n生成{args.mode}时间序列点云（密度倍数: {args.density_factor}, 跳帧间隔: {args.frame_skip}, 透明度: {args.start_alpha}-{args.end_alpha}）...")
            visualize_single_mode(data, args.mode, args.save_path, args.density_factor, use_time_colors, args.frame_skip, args.start_alpha, args.end_alpha)

if __name__ == '__main__':
    main()