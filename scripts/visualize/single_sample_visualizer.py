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


class SingleSampleVisualizer:
    """
    可视化单样本推理结果：输入数据 vs 预测数据
    """
    def __init__(self, data, assets_root,
                 sample_obj_points=500, sample_hand_points=300,
                 fig_size=(20, 10), animation_interval=200, arrow_length=0.1):
        """
        初始化可视化器

        参数:
            data: 从infer_single_sample.py输出的.npz文件中加载的数据
            assets_root (str): 资源目录路径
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
        self.input_file = data['input_file']

        # 初始化MANO层
        self.manolayer = get_mano_layer()

        # 提取帧数和数据
        self.extract_frames()

        # 处理点云数据
        self.process_point_clouds()

        # 图形和动画相关变量
        self.fig = None
        self.ax_input = None
        self.ax_predicted = None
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
        """从数据中提取帧数信息"""
        # 获取有效掩码
        self.input_hand_valid_mask = self.data['input_hand_valid_mask']
        self.input_obj_valid_mask = self.data['input_obj_valid_mask']

        # 计算有效帧
        combined_mask = self.input_hand_valid_mask & self.input_obj_valid_mask
        valid_indices = np.where(combined_mask)[0]

        if len(valid_indices) == 0:
            raise ValueError("No valid frames found for both hand and object")

        # 使用有效帧的数量作为T
        self.T = len(valid_indices)
        self.valid_indices = valid_indices
        self.num_frames = self.data['num_frames']  # 原始帧数

        print(f"Original frames: {self.num_frames}, Valid frames: {self.T}")
        print(f"Valid frame range: {valid_indices[0]} to {valid_indices[-1]}")

        # 提取基础数据
        self.hand_betas = self.data['hand_betas']
        self.default_obj_pcd = self.data['default_obj_pcd']
        self.default_obj_normals = self.data['default_obj_normals']

        # 提取输入数据（只取有效帧）
        self.input_obj_rot = self.data['input_obj_rot'][valid_indices]
        self.input_obj_transl = self.data['input_obj_transl'][valid_indices]
        self.input_hand_rot = self.data['input_hand_rot'][valid_indices]
        self.input_hand_transl = self.data['input_hand_transl'][valid_indices]
        self.input_hand_pca = self.data['input_hand_pca'][valid_indices]

        # 提取预测数据（只取有效帧）
        self.pred_hand_rot = self.data['pred_hand_rot'][0, valid_indices]  # 移除batch维度
        self.pred_hand_pca = self.data['pred_hand_pca'][0, valid_indices]
        self.pred_hand_transl = self.data['pred_hand_transl'][0, valid_indices]
        self.pred_obj_rot = self.data['pred_obj_rot'][0, valid_indices]
        self.pred_obj_transl = self.data['pred_obj_transl'][0, valid_indices]
        self.pred_hand_pcd = self.data['pred_hand_pcd'][0, valid_indices]
        self.pred_obj_pcd = self.data['pred_obj_pcd'][0, valid_indices]

        print(f"Data contains {self.T} valid frames for visualization")

    def process_point_clouds(self):
        """处理点云数据"""
        print("Processing point cloud data...")

        # 直接从推理结果中获取输入点云数据（只取有效帧）
        self.input_hand_pcd = self.data['input_hand_pcd'][self.valid_indices]
        self.input_obj_pcd = self.data['input_obj_pcd'][self.valid_indices]

        # 预测的点云已经在extract_frames中提取了

        # 计算手部关节
        self.input_hand_joints = np.matmul(self.manolayer.th_J_regressor, self.input_hand_pcd)
        self.input_hand_wrist = self.input_hand_joints[:, 0]

        self.predicted_hand_joints = np.matmul(self.manolayer.th_J_regressor, self.pred_hand_pcd)
        self.predicted_hand_wrist = self.predicted_hand_joints[:, 0]

        # 构造手指关节字典
        self.input_mano_joints = self._create_mano_joints_dict(self.input_hand_joints, self.input_hand_pcd)
        self.predicted_mano_joints = self._create_mano_joints_dict(self.predicted_hand_joints, self.pred_hand_pcd)

        print("Point cloud data processing completed")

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

        # 设置标题
        fig_title = f"Single Sample Inference | Object: {self.obj_name} | Input: {Path(self.input_file).name}"
        self.fig.suptitle(fig_title, fontsize=12)

        # 创建两个子图
        self.ax_input = self.fig.add_subplot(121, projection="3d")
        self.ax_predicted = self.fig.add_subplot(122, projection="3d")

        # 设置标题和坐标轴
        self.ax_input.set_title("Input Data")
        self.ax_predicted.set_title("Predicted Data")

        for ax in [self.ax_input, self.ax_predicted]:
            ax.set_xlim([-0.5, 0.5])
            ax.set_ylim([-0.5, 0.5])
            ax.set_zlim([-0.5, 0.5])
            ax.set_xlabel("X")
            ax.set_ylabel("Y")
            ax.set_zlabel("Z")

        # 添加键盘事件处理
        self.fig.canvas.mpl_connect('key_press_event', self._on_key_press)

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
        self.time_text = self.fig.text(0.5, 0.95, "", ha='center')

        # 添加图例
        self.ax_input.legend(loc='upper left', bbox_to_anchor=(0, 1))
        self.ax_predicted.legend(loc='upper left', bbox_to_anchor=(0, 1))

    def _setup_finger_scatters(self):
        """初始化手指关节的scatter对象"""
        # 为输入数据设置手指关节scatter
        self.input_finger_scatter_dict = {seg: {} for seg in self.finger_segments}
        for seg in self.finger_segments:
            for i, finger in enumerate(self.finger_order):
                color = self.input_gradients[seg][i]
                self.input_finger_scatter_dict[seg][finger] = self.ax_input.scatter(
                    [], [], [], color=color, s=100, marker="s", alpha=0.8
                )

        # 为预测数据设置手指关节scatter
        self.predicted_finger_scatter_dict = {seg: {} for seg in self.finger_segments}
        for seg in self.finger_segments:
            for i, finger in enumerate(self.finger_order):
                color = self.predicted_gradients[seg][i]
                self.predicted_finger_scatter_dict[seg][finger] = self.ax_predicted.scatter(
                    [], [], [], color=color, s=100, marker="s", alpha=0.8
                )

    def init_animation(self):
        """初始化动画状态"""
        # 清空所有scatter数据
        for scatter_dict in [self.input_scatter_dict, self.predicted_scatter_dict]:
            for scatter in scatter_dict.values():
                scatter._offsets3d = ([], [], [])

        # 清空手指关节scatter
        for scatter_dict in [self.input_finger_scatter_dict, self.predicted_finger_scatter_dict]:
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
            self.ax_input.set_title(f"Input Data [{status}]")
            self.ax_predicted.set_title(f"Predicted Data [{status}]")

    def update_frame(self, frame):
        """更新当前帧的数据"""
        if self.is_paused:
            return []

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
            self.pred_hand_pcd,
            self.predicted_hand_wrist,
            self.pred_obj_pcd,
            self.pred_obj_transl,
            self.predicted_scatter_dict,
            self.predicted_finger_scatter_dict,
            self.predicted_mano_joints,
            self.ax_predicted
        )

        # 更新时间文本
        actual_frame_idx = self.valid_indices[frame]
        self.time_text.set_text(f"Frame: {frame}/{self.T - 1} (Original: {actual_frame_idx}/{self.num_frames - 1})")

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
        plt.tight_layout()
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
        plt.tight_layout()
        self.anim.save(output_path, writer=writer_obj, dpi=dpi)
        print(f"Animation saved to: {output_path}")


def find_inference_files(search_dir):
    """在指定目录下查找所有推理结果文件"""
    inference_files = []
    for root, dirs, files in os.walk(search_dir):
        for file in files:
            if file.startswith('inference_results_') and file.endswith('.npz'):
                inference_files.append(os.path.join(root, file))
    inference_files.sort()
    return inference_files


def parse_args():
    parser = argparse.ArgumentParser(description='Visualize single sample inference results')
    parser.add_argument('--data_path', type=str, required=True,
                      help='Path to inference results .npz file or search directory')
    parser.add_argument('--assets_root', type=str, default='assets',
                      help='Assets directory path')
    parser.add_argument('--sample_hand', type=int, default=778,
                      help='Number of hand point cloud sampling points')
    parser.add_argument('--sample_obj', type=int, default=1024,
                      help='Number of object point cloud sampling points')
    parser.add_argument('--interval', type=int, default=20,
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


def load_inference_data(npz_path):
    """加载推理结果数据"""
    print(f"Loading inference results from: {npz_path}")
    data = np.load(npz_path, allow_pickle=True)

    # 将所有数据转换为标准字典格式
    result_data = {}
    for key in data.files:
        try:
            result_data[key] = data[key]
            if hasattr(data[key], 'item') and data[key].ndim == 0:
                # 处理零维数组（标量值）
                result_data[key] = data[key].item()
        except Exception as e:
            print(f"Warning: Skipping corrupted field {key}: {e}")
            continue

    print(f"Loaded data with {result_data['num_frames']} total frames")
    print(f"Object: {result_data['obj_name']}")
    print(f"Input file: {result_data['input_file']}")

    return result_data


if __name__ == "__main__":
    args = parse_args()

    # 检查路径是文件还是目录
    data_path = Path(args.data_path)

    if data_path.is_file() and data_path.suffix == '.npz':
        # 如果是直接指定的.npz文件
        npz_path = data_path
    else:
        # 如果是目录，搜索所有推理结果文件
        inference_files = find_inference_files(data_path)

        if not inference_files:
            print(f"No inference result files found under {data_path}")
            print("Please ensure you have run infer_single_sample.py first to generate inference results.")
            sys.exit(1)

        print("\nFound the following inference result files:")
        for i, path in enumerate(inference_files):
            print(f"[{i}] {path}")

        try:
            choice = int(input("\nPlease select file index to visualize: "))
            npz_path = inference_files[choice]
        except (ValueError, IndexError):
            print("Invalid selection, using the first file")
            npz_path = inference_files[0]

    # 加载推理结果数据
    data = load_inference_data(npz_path)

    # 创建可视化器
    visualizer = SingleSampleVisualizer(
        data=data,
        assets_root=args.assets_root,
        sample_obj_points=args.sample_obj,
        sample_hand_points=args.sample_hand,
        fig_size=(20, 10),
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