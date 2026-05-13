import os
import sys
import fpsample
import argparse
import trimesh
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import configs.env
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from pathlib import Path
from pytorch3d.structures import Meshes
from matplotlib.animation import FuncAnimation
from scipy.spatial.transform import Rotation as R
from pytorch3d.ops import sample_points_from_meshes
from hoir_net.utils.utils import generate_hand_pcd, generate_object_pcd, load_npy_data, generate_gradient, get_mano_layer

print(configs.env.DIR_GT_YCB)

class HandObjectAnimator:
    """
    使用动画同时展示原始数据和扰动后的手部和物体数据的可视化类。
    """
    def __init__(self, data, root_path,
                 sample_obj_points=500, sample_hand_points=300,
                 fig_size=(20, 8), animation_interval=200, arrow_length=0.1):
        """
        初始化动画参数与基本数据

        参数:
            data (dict): 包含原始数据和扰动数据的字典
            root_path (str): 工程根路径
            sample_obj_points (int): 物体点云下采样点数
            sample_hand_points (int): 手部网格下采样点数
            fig_size (tuple): 绘图窗口尺寸
            animation_interval (int): 动画帧间隔（毫秒）
            arrow_length (float): 方向箭头的长度
        """
        self.data = data
        self.sample_obj_points = sample_obj_points
        self.sample_hand_points = sample_hand_points
        self.fig_size = fig_size
        self.animation_interval = animation_interval
        self.arrow_length = arrow_length
        self.root_path = root_path.parent
        self.is_mirrored = data.get('is_mirrored', False)  # 获取镜像标志

        # 初始化 MANO 层用于计算手部点云
        self.manolayer = get_mano_layer()

        # 生成原始手部点云
        self.gt_rhand_verts = generate_hand_pcd(
            hand_pca=data["gt_hand_pca"],
            hand_rot=data["gt_hand_rot"],
            hand_transl=data["gt_hand_transl"],
            hand_betas=data["hand_betas"],
            mano_layer=self.manolayer
        )

        # 生成扰动后的手部点云
        self.perturbed_rhand_verts = generate_hand_pcd(
            hand_pca=data["perturbed_hand_pca"],
            hand_rot=data["perturbed_hand_rot"],
            hand_transl=data["perturbed_hand_transl"],
            hand_betas=data["hand_betas"],
            mano_layer=self.manolayer
        )

        # 提取原始和扰动后的物体数据
        self.gt_object_transl = data["gt_obj_transl"]
        self.gt_object_global_orient = data["gt_obj_rot"]
        self.perturbed_object_transl = data["perturbed_obj_transl"]
        self.perturbed_object_global_orient = data["perturbed_obj_rot"]

        self.gt_hand_rot = data["gt_hand_rot"]
        self.gt_hand_transl = data["gt_hand_transl"]
        self.perturbed_hand_rot = data["perturbed_hand_rot"]
        self.perturbed_hand_transl = data["perturbed_hand_transl"]

        # 生成物体点云
        self.default_object_pc = data["default_obj_pcd"]
        self.gt_object_pc = generate_object_pcd(
            obj_transl=self.gt_object_transl,
            obj_rot=self.gt_object_global_orient,
            default_obj_pcd=self.default_object_pc
        )
        self.perturbed_object_pc = generate_object_pcd(
            obj_transl=self.perturbed_object_transl,
            obj_rot=self.perturbed_object_global_orient,
            default_obj_pcd=self.default_object_pc
        )

        # 计算手部关节
        self.gt_rhand_joints = np.matmul(self.manolayer.th_J_regressor, self.gt_rhand_verts)
        self.gt_rhand_wrist = self.gt_rhand_joints[:, 0]
        self.perturbed_rhand_joints = np.matmul(self.manolayer.th_J_regressor, self.perturbed_rhand_verts)
        self.perturbed_rhand_wrist = self.perturbed_rhand_joints[:, 0]

        # 构造手指关节字典
        self.gt_mano_joints = self._create_mano_joints_dict(self.gt_rhand_joints, self.gt_rhand_verts)
        self.perturbed_mano_joints = self._create_mano_joints_dict(self.perturbed_rhand_joints, self.perturbed_rhand_verts)

        # 定义手指顺序和分段
        self.finger_order = ["thumb", "index", "middle", "ring", "pinky"]
        # 定义各关节段对应的 key 列表，方便后续绘制时按照相同顺序提取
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

        # 为扰动数据使用不同的颜色方案
        self.perturbed_gradients = {
            "tip": generate_gradient("#FFD700", "#B8860B", len(self.finger_order)),
            "distal": generate_gradient("#FF69B4", "#8B008B", len(self.finger_order)),
            "intermediate": generate_gradient("#00CED1", "#00008B", len(self.finger_order)),
            "proximal": generate_gradient("#DDA0DD", "#4B0082", len(self.finger_order)),
        }

        # 总帧数
        self.T = self.gt_rhand_verts.shape[0]

        # 初始化绘图对象
        self.fig = None
        self.ax_gt = None
        self.ax_perturbed = None
        self.gt_scatter_dict = {}
        self.perturbed_scatter_dict = {}
        self.time_text = None
        self.is_paused = False
        self.anim = None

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

        # 创建两个子图
        self.ax_gt = self.fig.add_subplot(121, projection="3d")
        self.ax_perturbed = self.fig.add_subplot(122, projection="3d")

        # 设置标题和坐标轴
        self.ax_gt.set_title("Ground Truth Data")
        self.ax_perturbed.set_title("Perturbed Data")

        for ax in [self.ax_gt, self.ax_perturbed]:
            ax.set_xlim([-0.5, 0.5])
            ax.set_ylim([-0.5, 0.5])
            ax.set_zlim([-0.5, 0.5])
            ax.set_xlabel("X")
            ax.set_ylabel("Y")
            ax.set_zlabel("Z")

        # 添加键盘事件处理
        self.fig.canvas.mpl_connect('key_press_event', self._on_key_press)

        # 初始化GT数据的散点图对象
        self.gt_scatter_dict.update({
            'hand': self.ax_gt.scatter([], [], [], color="red", s=20, label="Hand Vertices"),
            'wrist': self.ax_gt.scatter([], [], [], color="magenta", s=50, marker="o", label="Wrist"),
            'obj': self.ax_gt.scatter([], [], [], color="blue", s=2, label="Object Points"),
            'obj_center': self.ax_gt.scatter([], [], [], color="green", s=50, marker="*", label="Object Center")
        })

        # 初始化扰动数据的散点图对象
        self.perturbed_scatter_dict.update({
            'hand': self.ax_perturbed.scatter([], [], [], color="orange", s=20, label="Hand Vertices"),
            'wrist': self.ax_perturbed.scatter([], [], [], color="purple", s=50, marker="o", label="Wrist"),
            'obj': self.ax_perturbed.scatter([], [], [], color="cyan", s=2, label="Object Points"),
            'obj_center': self.ax_perturbed.scatter([], [], [], color="lime", s=50, marker="*", label="Object Center")
        })

        # 初始化手指关节的scatter
        self._setup_finger_scatters()

        # 添加时间文本
        self.time_text = self.fig.text(0.4, 0.95, "", ha='center')

        # 添加图例
        self.ax_gt.legend()
        self.ax_perturbed.legend()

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

        # 为扰动数据设置手指关节scatter
        self.perturbed_finger_scatter_dict = {seg: {} for seg in self.finger_segments}
        for seg in self.finger_segments:
            for i, finger in enumerate(self.finger_order):
                color = self.perturbed_gradients[seg][i]
                self.perturbed_finger_scatter_dict[seg][finger] = self.ax_perturbed.scatter(
                    [], [], [], color=color, s=150, marker="s",
                    label=f"{finger} {seg}" if seg == "tip" and i == 0 else None
                )

    def init_animation(self):
        """初始化动画状态"""
        # 清空所有scatter数据
        for scatter_dict in [self.gt_scatter_dict, self.perturbed_scatter_dict]:
            for scatter in scatter_dict.values():
                scatter._offsets3d = ([], [], [])

        # 清空手指关节scatter
        for scatter_dict in [self.gt_finger_scatter_dict, self.perturbed_finger_scatter_dict]:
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
            self.ax_perturbed.set_title(f"Perturbed Data [{status}]")

    def update_frame(self, frame):
        """更新当前帧的数据"""
        if self.is_paused:
            return []

        # 更新GT数据
        self._update_subplot_data(
            frame,
            self.gt_rhand_verts,
            self.gt_rhand_wrist,
            self.gt_object_pc,
            self.gt_object_transl,
            self.gt_hand_rot,
            self.gt_hand_transl,
            self.gt_object_global_orient,
            self.gt_scatter_dict,
            self.gt_finger_scatter_dict,
            self.gt_mano_joints,
            self.ax_gt
        )

        # 更新扰动数据
        self._update_subplot_data(
            frame,
            self.perturbed_rhand_verts,
            self.perturbed_rhand_wrist,
            self.perturbed_object_pc,
            self.perturbed_object_transl,
            self.perturbed_hand_rot,
            self.perturbed_hand_transl,
            self.perturbed_object_global_orient,
            self.perturbed_scatter_dict,
            self.perturbed_finger_scatter_dict,
            self.perturbed_mano_joints,
            self.ax_perturbed
        )

        # 更新时间文本
        self.time_text.set_text(f"Frame: {frame}/{self.T - 1}")

        return []

    def _update_subplot_data(self, frame, hand_verts, wrist, obj_pc, obj_transl,
                           hand_rot, hand_transl, obj_orient, scatter_dict,
                           finger_scatter_dict, mano_joints, ax):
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

def parse_args():
    parser = argparse.ArgumentParser(description='Hand-Object Interaction Visualization with Perturbation')
    parser.add_argument('--data_path', type=str, required=True,
                      help='Path to search for .npy files')
    parser.add_argument('--assets_root', type=str, default='assets',
                      help='Root path for assets (MANO models and object models)')
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()

    # 1. 获取用户指定的数据搜索路径
    data_path = Path(args.data_path)
    if not data_path.exists():
        print(f"错误：路径 {data_path} 不存在")
        sys.exit(1)

    # 2. 获取资源根路径
    assets_root = Path(args.assets_root)
    if not assets_root.exists():
        print(f"错误：资源路径 {assets_root} 不存在")
        sys.exit(1)

    # 3. 在指定路径下递归搜索所有 .npy 文件
    npy_list = list(data_path.rglob("*.npy"))
    if not npy_list:
        print(f"在 {data_path} 下没有找到任何 .npy 文件。")
        sys.exit(1)

    # 4. 列表展示并让用户选择
    print("找到以下 .npy 文件：")
    for idx, p in enumerate(npy_list):
        print(f"  [{idx}] {p.relative_to(data_path)}")

    try:
        choice = int(input("请输入要加载的文件索引："))
        npy_path = npy_list[choice]
    except (ValueError, IndexError):
        print("无效的索引，程序退出。")
        sys.exit(1)

    print(f"正在加载：{npy_path}")
    data = load_npy_data(str(npy_path))

    # 5. 创建动画器实例
    animator = HandObjectAnimator(
        data,
        root_path=assets_root,
        sample_obj_points=2048,
        sample_hand_points=1024,
        fig_size=(20, 8),  # 加宽窗口以适应两个子图
        animation_interval=200,
        arrow_length=0.1,
    )
    animator.start_animation()