import os
import sys
import fpsample
import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from pathlib import Path
from matplotlib.animation import FuncAnimation, FFMpegWriter, PillowWriter
from scipy.spatial.transform import Rotation as R
import torch
from pytorch3d.transforms import matrix_to_axis_angle, rotation_6d_to_matrix

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import configs.env
from hoir_net.utils.utils import generate_hand_pcd, generate_object_pcd, load_npy_data, generate_gradient, get_mano_layer

class PredictionVisualizer:
    """
    同时可视化三种数据：原始GT数据、输入数据、模型预测的数据
    """
    def __init__(self, data, assets_root,
                 sample_obj_points=500, sample_hand_points=300,
                 fig_size=(30, 10), animation_interval=200, arrow_length=0.1):
        """
        初始化可视化器

        参数:
            data_path (str): 包含模型预测数据的.npz文件路径
            assets_root (str): 资源目录路径
            batch_idx (int): 要可视化的批次索引
            sample_obj_points (int): 物体点云采样点数量
            sample_hand_points (int): 手部点云采样点数量
            fig_size (tuple): 图形窗口大小
            animation_interval (int): 动画间隔(ms)
            arrow_length (float): 方向箭头长度
        """
        self.sample_obj_points = sample_obj_points
        self.sample_hand_points = sample_hand_points
        self.fig_size = fig_size
        self.animation_interval = animation_interval
        self.arrow_length = arrow_length
        self.assets_root = Path(assets_root)

        # 加载数据
        self.data = data
        self.obj_name = data['obj_name']
        self.raw_data_path = data['raw_data_path']

        # 获取数据处理标志
        self.is_mirrored = data.get('is_mirrored', 0) == 1
        self.is_perturbed = data.get('is_perturbed', 0) == 1

        # 初始化MANO层
        self.manolayer = get_mano_layer()

        # 提取帧数
        self.extract_frames()

        # 生成所有点云数据
        self.generate_point_clouds()

        # 图形和动画相关变量
        self.fig = None
        self.ax_gt = None
        self.ax_input = None
        self.ax_predicted = None
        self.gt_scatter_dict = {}
        self.input_scatter_dict = {}
        self.predicted_scatter_dict = {}
        self.time_text = None
        self.is_paused = False
        self.anim = None

        # 手指相关数据
        self.finger_order = ["thumb", "index", "middle", "ring", "pinky"]
        self.finger_segments = {
            "tip": [f"{f}_tip" for f in self.finger_order],
            "distal": [f"{f}_distal" for f in self.finger_order],
            "intermediate": [f"{f}_intermediate" for f in self.finger_order],
            "proximal": [f"{f}_proximal" for f in self.finger_order],
        }

        # 生成颜色渐变
        self.gt_gradients = {
            "tip": generate_gradient("#FFA07A", "#8B0000", len(self.finger_order)),
            "distal": generate_gradient("#98FB98", "#006400", len(self.finger_order)),
            "intermediate": generate_gradient("#87CEEB", "#00008B", len(self.finger_order)),
            "proximal": generate_gradient("#9370DB", "#4B0082", len(self.finger_order)),
        }

        self.input_gradients = {
            "tip": generate_gradient("#FFD700", "#B8860B", len(self.finger_order)),
            "distal": generate_gradient("#FF69B4", "#8B008B", len(self.finger_order)),
            "intermediate": generate_gradient("#00CED1", "#00008B", len(self.finger_order)),
            "proximal": generate_gradient("#DDA0DD", "#4B0082", len(self.finger_order)),
        }

        self.predicted_gradients = {
            "tip": generate_gradient("#FF6347", "#8B0000", len(self.finger_order)),
            "distal": generate_gradient("#7CFC00", "#006400", len(self.finger_order)),
            "intermediate": generate_gradient("#1E90FF", "#00008B", len(self.finger_order)),
            "proximal": generate_gradient("#BA55D3", "#4B0082", len(self.finger_order)),
        }

    def extract_frames(self):
        """从数据中提取帧数和批次信息"""
        # 获取有效掩码
        hand_valid_mask = self.data['hand_valid_mask']
        obj_valid_mask = self.data['obj_valid_mask']

        # 计算两个掩码共同为True的范围
        combined_mask = hand_valid_mask & obj_valid_mask
        valid_indices = np.where(combined_mask)[0]

        if len(valid_indices) == 0:
            raise ValueError("No valid frames found for both hand and object")

        # 使用有效帧的数量作为T
        self.T = len(valid_indices)
        self.valid_indices = valid_indices

        print(f"Original frames: {len(hand_valid_mask)}, Valid frames: {self.T}")
        print(f"Valid frame range: {valid_indices[0]} to {valid_indices[-1]}")

        self.hand_betas = self.data['hand_betas']
        self.default_obj_pcd = self.data['default_obj_pcd']

        # 提取GT数据（只取有效帧）
        self.gt_obj_rot = self.data['gt_obj_rot'][valid_indices]
        self.gt_obj_transl = self.data['gt_obj_transl'][valid_indices]
        self.gt_hand_rot = self.data['gt_hand_rot'][valid_indices]
        self.gt_hand_transl = self.data['gt_hand_transl'][valid_indices]
        self.gt_hand_pca = self.data['gt_hand_pca'][valid_indices]

        # 提取输入数据（只取有效帧）
        self.input_obj_rot = self.data['input_obj_rot'][valid_indices]
        self.input_obj_transl = self.data['input_obj_transl'][valid_indices]
        self.input_hand_rot = self.data['input_hand_rot'][valid_indices]
        self.input_hand_transl = self.data['input_hand_transl'][valid_indices]
        self.input_hand_pca = self.data['input_hand_pca'][valid_indices]

        # 提取预测数据（只取有效帧）
        self.pred_params = self.data['pred_params'][valid_indices]

        # 解析预测参数
        self.extract_prediction_params()

        print(f"Data contains {self.T} frames")

    def extract_prediction_params(self):
        """从预测参数中提取出各个分量"""
        # 根据HOIRN.py中的处理方式，pred_params包含了63个参数，顺序为：
        # [obj_6d(6D), obj_transl(3D), hand_6d(6D), hand_transl(3D), hand_pca(45D)]

        # 提取6D旋转参数
        obj_6d = self.pred_params[:, :6]  # 前6维是物体旋转的6D表示
        self.predicted_obj_transl = self.pred_params[:, 6:9]  # 接下来3维是物体平移
        hand_6d = self.pred_params[:, 9:15]  # 接下来6维是手部旋转的6D表示
        self.predicted_hand_transl = self.pred_params[:, 15:18]  # 接下来3维是手部平移
        self.predicted_hand_pca = self.pred_params[:, 18:]  # 剩余的是手部PCA参数

        # 将参数转换为PyTorch张量
        obj_6d_tensor = torch.from_numpy(obj_6d).float()
        hand_6d_tensor = torch.from_numpy(hand_6d).float()

        obj_mat = rotation_6d_to_matrix(obj_6d_tensor)
        hand_mat = rotation_6d_to_matrix(hand_6d_tensor)

        # 将旋转矩阵转换为轴角表示
        self.predicted_obj_rot = matrix_to_axis_angle(obj_mat).numpy()
        self.predicted_hand_rot = matrix_to_axis_angle(hand_mat).numpy()

    def generate_point_clouds(self):
        """生成所有需要可视化的点云数据"""
        print("Generating point cloud data...")

        # 使用有效帧索引提取点云数据
        self.gt_hand_pcd = self.data['gt_hand_pcd'][self.valid_indices]
        self.input_hand_pcd = self.data['input_hand_pcd'][self.valid_indices]
        self.gt_obj_pcd = self.data['gt_obj_pcd'][self.valid_indices]
        self.input_obj_pcd = self.data['input_obj_pcd'][self.valid_indices]

        # 生成预测的手部点云
        self.predicted_hand_pcd = generate_hand_pcd(
            hand_pca=self.predicted_hand_pca,
            hand_rot=self.predicted_hand_rot,
            hand_transl=self.predicted_hand_transl,
            hand_betas=self.hand_betas,
            mano_layer=self.manolayer
        )
        # 生成预测的物体点云
        self.predicted_obj_pcd = generate_object_pcd(
            obj_transl=self.predicted_obj_transl,
            obj_rot=self.predicted_obj_rot,
            default_obj_pcd=self.default_obj_pcd
        )

        # 计算手部关节
        self.gt_hand_joints = np.matmul(self.manolayer.th_J_regressor, self.gt_hand_pcd)
        self.gt_hand_wrist = self.gt_hand_joints[:, 0]

        self.input_hand_joints = np.matmul(self.manolayer.th_J_regressor, self.input_hand_pcd)
        self.input_hand_wrist = self.input_hand_joints[:, 0]

        self.predicted_hand_joints = np.matmul(self.manolayer.th_J_regressor, self.predicted_hand_pcd)
        self.predicted_hand_wrist = self.predicted_hand_joints[:, 0]

        # 构造手指关节字典
        self.gt_mano_joints = self._create_mano_joints_dict(self.gt_hand_joints, self.gt_hand_pcd)
        self.input_mano_joints = self._create_mano_joints_dict(self.input_hand_joints, self.input_hand_pcd)
        self.predicted_mano_joints = self._create_mano_joints_dict(self.predicted_hand_joints, self.predicted_hand_pcd)

        print("Point cloud data generation completed")

    def _create_mano_joints_dict(self, joints, verts):
        """创建手指关节字典"""
        return {
            "index_proximal": joints[:, 1],
            "index_intermediate": joints[:, 2],
            "index_distal": joints[:, 3],
            "index_tip": verts[:, 353],
            "middle_proximal": joints[:, 4],
            "middle_intermediate": joints[:, 5],
            "middle_distal": joints[:, 6],
            "middle_tip": verts[:, 467],
            "pinky_proximal": joints[:, 7],
            "pinky_intermediate": joints[:, 8],
            "pinky_distal": joints[:, 9],
            "pinky_tip": verts[:, 695],
            "ring_proximal": joints[:, 10],
            "ring_intermediate": joints[:, 11],
            "ring_distal": joints[:, 12],
            "ring_tip": verts[:, 576],
            "thumb_proximal": joints[:, 13],
            "thumb_intermediate": joints[:, 14],
            "thumb_distal": joints[:, 15],
            "thumb_tip": verts[:, 766],
        }

    def _setup_plot(self):
        """初始化绘图窗口和对象"""
        self.fig = plt.figure(figsize=self.fig_size)

        # 设置标题，包含元数据信息和处理标志
        processing_flags = []
        if self.is_mirrored:
            processing_flags.append("Mirrored")
        if self.is_perturbed:
            processing_flags.append("Perturbed")

        flag_str = f" [{', '.join(processing_flags)}]" if processing_flags else ""
        fig_title = f"Object: {self.obj_name} | Metadata: {self.raw_data_path}{flag_str}"
        self.fig.suptitle(fig_title, fontsize=12)

        # 创建三个子图
        self.ax_gt = self.fig.add_subplot(131, projection="3d")
        self.ax_input = self.fig.add_subplot(132, projection="3d")
        self.ax_predicted = self.fig.add_subplot(133, projection="3d")

        # 设置标题和坐标轴
        self.ax_gt.set_title("Ground Truth Data")
        self.ax_input.set_title("Input Data")
        self.ax_predicted.set_title("Predicted Data")

        for ax in [self.ax_gt, self.ax_input, self.ax_predicted]:
            ax.set_xlim([-0.5, 0.5])
            ax.set_ylim([-0.5, 0.5])
            ax.set_zlim([-0.5, 0.5])
            ax.set_xlabel("X")
            ax.set_ylabel("Y")
            ax.set_zlabel("Z")

        # 添加键盘事件处理
        self.fig.canvas.mpl_connect('key_press_event', self._on_key_press)

        # 初始化GT数据的散点图对象
        self.gt_scatter_dict = {
            'hand': self.ax_gt.scatter([], [], [], color="red", s=20, label="Hand Vertices"),
            'wrist': self.ax_gt.scatter([], [], [], color="magenta", s=50, marker="o", label="Wrist"),
            'obj': self.ax_gt.scatter([], [], [], color="blue", s=2, label="Object Points"),
            'obj_center': self.ax_gt.scatter([], [], [], color="green", s=50, marker="*", label="Object Center")
        }

        # 初始化输入数据的散点图对象
        self.input_scatter_dict = {
            'hand': self.ax_input.scatter([], [], [], color="orange", s=20, label="Hand Vertices"),
            'wrist': self.ax_input.scatter([], [], [], color="purple", s=50, marker="o", label="Wrist"),
            'obj': self.ax_input.scatter([], [], [], color="cyan", s=2, label="Object Points"),
            'obj_center': self.ax_input.scatter([], [], [], color="lime", s=50, marker="*", label="Object Center")
        }

        # 初始化预测数据的散点图对象
        self.predicted_scatter_dict = {
            'hand': self.ax_predicted.scatter([], [], [], color="yellow", s=20, label="Hand Vertices"),
            'wrist': self.ax_predicted.scatter([], [], [], color="darkorange", s=50, marker="o", label="Wrist"),
            'obj': self.ax_predicted.scatter([], [], [], color="dodgerblue", s=2, label="Object Points"),
            'obj_center': self.ax_predicted.scatter([], [], [], color="limegreen", s=50, marker="*", label="Object Center")
        }

        # 初始化手指关节的scatter
        self._setup_finger_scatters()

        # 添加时间文本
        self.time_text = self.fig.text(0.4, 0.95, "", ha='center')

        # 添加图例
        self.ax_gt.legend()
        self.ax_input.legend()
        self.ax_predicted.legend()

    def _setup_finger_scatters(self):
        """初始化手指关节的scatter对象"""
        # 为GT数据设置手指关节scatter
        self.gt_finger_scatter_dict = {seg: {} for seg in self.finger_segments}
        for seg in self.finger_segments:
            for i, finger in enumerate(self.finger_order):
                color = self.gt_gradients[seg][i]
                self.gt_finger_scatter_dict[seg][finger] = self.ax_gt.scatter(
                    [], [], [], color=color, s=150, marker="s",
                    label=f"{finger} {seg}" if seg == "tip" and i == 0 else None
                )

        # 为输入数据设置手指关节scatter
        self.input_finger_scatter_dict = {seg: {} for seg in self.finger_segments}
        for seg in self.finger_segments:
            for i, finger in enumerate(self.finger_order):
                color = self.input_gradients[seg][i]
                self.input_finger_scatter_dict[seg][finger] = self.ax_input.scatter(
                    [], [], [], color=color, s=150, marker="s",
                    label=f"{finger} {seg}" if seg == "tip" and i == 0 else None
                )

        # 为预测数据设置手指关节scatter
        self.predicted_finger_scatter_dict = {seg: {} for seg in self.finger_segments}
        for seg in self.finger_segments:
            for i, finger in enumerate(self.finger_order):
                color = self.predicted_gradients[seg][i]
                self.predicted_finger_scatter_dict[seg][finger] = self.ax_predicted.scatter(
                    [], [], [], color=color, s=150, marker="s",
                    label=f"{finger} {seg}" if seg == "tip" and i == 0 else None
                )

    def init_animation(self):
        """初始化动画状态"""
        # 清空所有scatter数据
        for scatter_dict in [self.gt_scatter_dict, self.input_scatter_dict, self.predicted_scatter_dict]:
            for scatter in scatter_dict.values():
                scatter._offsets3d = ([], [], [])

        # 清空手指关节scatter
        for scatter_dict in [self.gt_finger_scatter_dict, self.input_finger_scatter_dict, self.predicted_finger_scatter_dict]:
            for seg in scatter_dict:
                for finger in scatter_dict[seg]:
                    scatter_dict[seg][finger]._offsets3d = ([], [], [])

        self.time_text.set_text("")
        return []

    def update_finger_joints(self, frame, joints_dict, scatter_dict):
        """更新手指关节位置"""
        for seg, keys in self.finger_segments.items():
            for finger in self.finger_order:
                key = f"{finger}_{seg}"
                point = joints_dict[key][frame]
                scatter_dict[seg][finger]._offsets3d = ([point[0]], [point[1]], [point[2]])

    def _on_key_press(self, event):
        """处理键盘事件"""
        if event.key == ' ':
            self.is_paused = not self.is_paused
            status = "Paused" if self.is_paused else "Playing"
            self.ax_gt.set_title(f"Ground Truth Data [{status}]")
            self.ax_input.set_title(f"Input Data [{status}]")
            self.ax_predicted.set_title(f"Predicted Data [{status}]")

    def update_frame(self, frame):
        """更新当前帧的数据"""
        if self.is_paused:
            return []

        # 更新GT数据
        self._update_subplot_data(
            frame,
            self.gt_hand_pcd,
            self.gt_hand_wrist,
            self.gt_obj_pcd,
            self.gt_obj_transl,
            self.gt_scatter_dict,
            self.gt_finger_scatter_dict,
            self.gt_mano_joints,
            self.ax_gt
        )

        # 更新输入数据
        self._update_subplot_data(
            frame,
            self.input_hand_pcd,
            self.input_hand_wrist,
            self.input_obj_pcd,
            self.input_obj_transl,
            self.input_scatter_dict,
            self.input_finger_scatter_dict,
            self.input_mano_joints,
            self.ax_input
        )

        # 更新预测数据
        self._update_subplot_data(
            frame,
            self.predicted_hand_pcd,
            self.predicted_hand_wrist,
            self.predicted_obj_pcd,
            self.predicted_obj_transl,
            self.predicted_scatter_dict,
            self.predicted_finger_scatter_dict,
            self.predicted_mano_joints,
            self.ax_predicted
        )

        # 更新时间文本
        self.time_text.set_text(f"Frame: {frame}/{self.T - 1}")

        return []

    def _update_subplot_data(self, frame, hand_verts, wrist, obj_pc, obj_transl,
                             scatter_dict, finger_scatter_dict, mano_joints, ax):
        """更新单个子图的数据"""
        # 采样点
        idx_hand = np.linspace(0, hand_verts[frame].shape[0] - 1, self.sample_hand_points, dtype=int)
        idx_obj = np.linspace(0, obj_pc[frame].shape[0] - 1, self.sample_obj_points, dtype=int)

        hand_points = hand_verts[frame][idx_hand]
        obj_points = obj_pc[frame][idx_obj]

        # 更新散点图
        scatter_dict['hand']._offsets3d = (hand_points[:, 0], hand_points[:, 1], hand_points[:, 2])
        scatter_dict['wrist']._offsets3d = ([wrist[frame][0]], [wrist[frame][1]], [wrist[frame][2]])
        scatter_dict['obj']._offsets3d = (obj_points[:, 0], obj_points[:, 1], obj_points[:, 2])
        scatter_dict['obj_center']._offsets3d = ([obj_transl[frame][0]], [obj_transl[frame][1]], [obj_transl[frame][2]])

        # 更新手指关节
        self.update_finger_joints(frame, mano_joints, finger_scatter_dict)

    def start_animation(self):
        """启动动画"""
        self._setup_plot()
        self.anim = FuncAnimation(
            self.fig,
            self.update_frame,
            frames=self.T,
            init_func=self.init_animation,
            interval=self.animation_interval,
            blit=False
        )
        plt.show()

    def save_animation(self, output_path, fps=10, dpi=100, writer='pillow'):
        """
        保存动画到文件

        参数:
            output_path (str): 输出文件路径，支持.gif、.mp4等格式
            fps (int): 每秒帧数
            dpi (int): 分辨率（每英寸点数）
            writer (str): 使用的写入器，可选 'pillow'（适用于GIF）或 'ffmpeg'（适用于MP4）
        """
        print(f"Setting up animation...")
        self._setup_plot()

        # 创建动画
        self.anim = FuncAnimation(
            self.fig,
            self.update_frame,
            frames=self.T,
            init_func=self.init_animation,
            interval=self.animation_interval,
            blit=False
        )

        # 确保输出目录存在
        output_dir = os.path.dirname(output_path)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir)

        # 根据文件扩展名选择合适的写入器
        if writer == 'ffmpeg':
            writer_obj = FFMpegWriter(fps=fps)
            if not output_path.endswith('.mp4'):
                output_path += '.mp4'
            print(f"Saving animation as MP4... (This may take a few minutes)")
        else:  # 默认使用pillow
            writer_obj = PillowWriter(fps=fps)
            if not output_path.endswith('.gif'):
                output_path += '.gif'
            print(f"Saving animation as GIF... (This may take a few minutes)")

        # 保存动画
        self.anim.save(output_path, writer=writer_obj, dpi=dpi)
        print(f"Animation saved to: {output_path}")


def find_npz_files(search_dir):
    """在指定目录下查找所有.npz文件"""
    npz_files = []
    for root, dirs, files in os.walk(search_dir):
        for file in files:
            if file.endswith('.npz'):
                npz_files.append(os.path.join(root, file))
    npz_files.sort()
    return npz_files


def parse_args():
    parser = argparse.ArgumentParser(description='Visualize GT, input and predicted data')
    parser.add_argument('--data_path', type=str, default='experiments',
                      help='Path to .npz file with prediction data or search directory')
    parser.add_argument('--assets_root', type=str, default='assets',
                      help='Assets directory path')
    parser.add_argument('--sample_hand', type=int, default=778,
                      help='Number of hand point cloud sampling points')
    parser.add_argument('--sample_obj', type=int, default=1024,
                      help='Number of object point cloud sampling points')
    parser.add_argument('--interval', type=int, default=200,
                      help='Animation frame interval in milliseconds')
    parser.add_argument('--save_animation', type=str, default='',
                      help='Save animation to file path, supports .gif, .mp4 etc. No save if not specified')
    parser.add_argument('--save_fps', type=int, default=10,
                      help='Frame rate for saved animation')
    parser.add_argument('--save_dpi', type=int, default=100,
                      help='DPI (resolution) for saved animation')
    parser.add_argument('--writer', type=str, default='ffmpeg', choices=['pillow', 'ffmpeg'],
                      help='Animation writer, pillow for GIF, ffmpeg for MP4')
    return parser.parse_args()


def show_batch_info(npz_path):
    """显示批次信息并让用户选择"""
    data = np.load(npz_path, allow_pickle=True)

    # 安全地读取数据，跳过损坏的字段
    safe_data = {}
    for key in data.files:
        try:
            safe_data[key] = data[key]
        except Exception as e:
            print(f"Warning: Skipping corrupted field {key}: {e}")
            continue

    batch_size = len(safe_data["data_type"])

    print(f"Batch count: {batch_size}")
    print("\nAvailable batches:")
    for i in range(batch_size):
        print(f"[{i}] Batch {i}, Object: {data['obj_name'][i]}, Metadata path: {data['raw_data_path'][i]}")

    try:
        batch_idx = int(input("\nPlease select batch index to visualize: "))
        if batch_idx < 0 or batch_idx >= batch_size:
            print(f"Invalid batch index, using default batch 0")
            batch_idx = 0
    except ValueError:
        print("Invalid selection, using default batch 0")
        batch_idx = 0

    return safe_data, batch_idx, batch_size

def filter_data(data, batch_idx, batch_size):
    """按照 batch_idx 过滤数据"""
    print(f"Loading data for batch {batch_idx}")

    filtered_data = {}
    for k, v in data.items():
        if isinstance(v, np.ndarray):
            if v.ndim > 0 and v.shape[0] == batch_size:
                filtered_data[k] = v[batch_idx]
            else:
                filtered_data[k] = v
        else:
            filtered_data[k] = v

    return filtered_data


if __name__ == "__main__":
    args = parse_args()

    # 检查路径是文件还是目录
    data_path = Path(args.data_path)

    if data_path.is_file() and data_path.suffix == '.npz':
        # 如果是直接指定的.npz文件
        npz_path = data_path
    else:
        # 如果是目录，搜索所有.npz文件
        npz_files = find_npz_files(data_path)

        if not npz_files:
            print(f"No .npz files found under {data_path}")
            sys.exit(1)

        print("\nFound the following data files:")
        for i, path in enumerate(npz_files):
            print(f"[{i}] {path}")

        try:
            choice = int(input("\nPlease select file index to visualize: "))
            npz_path = npz_files[choice]
        except (ValueError, IndexError):
            print("Invalid selection, exiting")
            sys.exit(1)

    # 显示批次信息并让用户选择
    data, batch_idx, batch_size = show_batch_info(npz_path)
    data = filter_data(data, batch_idx, batch_size)

    visualizer = PredictionVisualizer(
        data=data,
        assets_root=args.assets_root,
        sample_obj_points=args.sample_obj,
        sample_hand_points=args.sample_hand,
        fig_size=(30, 10),
        animation_interval=args.interval
    )

    # 检查是否需要保存动画
    if args.save_animation:
        visualizer.save_animation(
            output_path=args.save_animation,
            fps=args.save_fps,
            dpi=args.save_dpi,
            writer=args.writer
        )
    else:
        visualizer.start_animation()