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
from hoir_net.utils import generate_hand_pcd, generate_object_pcd, load_npy_data, generate_gradient, get_mano_layer

print(configs.env.DIR_GT_YCB)

class HandObjectAnimator:
    """
    使用动画展示手部和物体数据的可视化类。

    该类实现了：
      - 绘图窗口和各图形对象的初始化
      - 每一帧数据的更新：包括下采样显示手部顶点、物体点云、方向箭头以及手指关节（按照 tip, distal, intermediate, proximal 分组且颜色渐变）
      - 动画的启动与展示
    """
    def __init__(self, data, root_path,
                 sample_obj_points=500, sample_hand_points=300,
                 fig_size=(10, 8), animation_interval=200, arrow_length=0.1):
        """
        初始化动画参数与基本数据

        参数:
            data (dict): 通过 load_npy_data 加载的数据字典；其中包含以下键：
                - "obj_file_path", "gt_obj_transl", "gt_obj_rot"
                - "gt_hand_pca", "gt_hand_rot", "gt_hand_transl", "hand_betas"
                - "obj_pcd": 物体点云数据
            root_path (str): 工程根路径，用于定位 MANO 模型资源和 obj 文件
            sample_obj_points (int): 物体点云下采样点数（动画时显示的数量）
            sample_hand_points (int): 手部网格下采样点数（动画时显示的数量）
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

        # 使用 generate_hand_pcd 生成手部点云
        self.rhand_verts = generate_hand_pcd(
            hand_pca=data["gt_hand_pca"],
            hand_rot=data["gt_hand_rot"],
            hand_transl=data["gt_hand_transl"],
            hand_betas=data["hand_betas"],
            mano_layer=self.manolayer
        )

        # 提取物体的平移和旋转信息（旋转：轴角表示）
        self.object_transl = data["gt_obj_transl"]
        self.object_global_orient = data["gt_obj_rot"]

        self.hand_rot = data["gt_hand_rot"]
        self.hand_transl = data["gt_hand_transl"]

        # 使用处理好的物体点云数据
        self.default_object_pc = data["default_obj_pcd"]
        self.object_pc = generate_object_pcd(
            obj_transl=self.object_transl,
            obj_rot=self.object_global_orient,
            default_obj_pcd=self.default_object_pc
        )

        # 计算手部关节
        self.rhand_joints = np.matmul(self.manolayer.th_J_regressor, self.rhand_verts)
        self.rhand_wrist = self.rhand_joints[:, 0]  # 手腕位置

        # 构造手指各关节的字典，注意这里按照关节名从手指端到近端划分
        # 注意：为了便于按照大拇指到小拇指的顺序显示，后面会采用 finger_order 定义顺序
        self.mano_joints = {
            "index_proximal": self.rhand_joints[:, 1],
            "index_intermediate": self.rhand_joints[:, 2],
            "index_distal": self.rhand_joints[:, 3],
            "index_tip": self.rhand_verts[:, 353],
            "middle_proximal": self.rhand_joints[:, 4],
            "middle_intermediate": self.rhand_joints[:, 5],
            "middle_distal": self.rhand_joints[:, 6],
            "middle_tip": self.rhand_verts[:, 467],
            "pinky_proximal": self.rhand_joints[:, 7],
            "pinky_intermediate": self.rhand_joints[:, 8],
            "pinky_distal": self.rhand_joints[:, 9],
            "pinky_tip": self.rhand_verts[:, 695],
            "ring_proximal": self.rhand_joints[:, 10],
            "ring_intermediate": self.rhand_joints[:, 11],
            "ring_distal": self.rhand_joints[:, 12],
            "ring_tip": self.rhand_verts[:, 576],
            "thumb_proximal": self.rhand_joints[:, 13],
            "thumb_intermediate": self.rhand_joints[:, 14],
            "thumb_distal": self.rhand_joints[:, 15],
            "thumb_tip": self.rhand_verts[:, 766],
        }

        # 定义手指顺序，从大拇指到小拇指
        self.finger_order = ["thumb", "index", "middle", "ring", "pinky"]
        # 定义各关节段对应的 key 列表，方便后续绘制时按照相同顺序提取
        self.finger_segments = {
            "tip": [f"{f}_tip" for f in self.finger_order],
            "distal": [f"{f}_distal" for f in self.finger_order],
            "intermediate": [f"{f}_intermediate" for f in self.finger_order],
            "proximal": [f"{f}_proximal" for f in self.finger_order],
        }
        # 生成每个关节段的颜色渐变列表（从大拇指到小拇指）
        self.gradients = {
            "tip": generate_gradient("#FFA07A", "#8B0000", len(self.finger_order)),
            "distal": generate_gradient("#98FB98", "#006400", len(self.finger_order)),
            "intermediate": generate_gradient("#87CEEB", "#00008B", len(self.finger_order)),
            "proximal": generate_gradient("#9370DB", "#4B0082", len(self.finger_order)),
        }

        # 总帧数
        self.T = self.rhand_verts.shape[0]

        # 初始化绘图对象，相关 scatter 对象稍后在 _setup_plot 中创建
        self.fig = None
        self.ax = None
        self.hand_scatter = None
        self.wrist_scatter = None
        self.obj_scatter = None
        self.obj_center_scatter = None
        self.time_text = None

        # 箭头对象（初始为空，后续在更新时创建）
        self.hand_arrow = None
        self.object_arrow = None

        # 用于存储手指关节的 scatter 对象，每个段为一组，每个组内按手指存放
        self.finger_scatter_dict = {}

        # 添加暂停状态变量
        self.is_paused = False

        # 动画对象
        self.anim = None

    def _setup_plot(self):
        """
        初始化绘图窗口和各个图形对象，包括手部顶点、物体点云、箭头、以及各手指关节散点
        """
        self.fig = plt.figure(figsize=self.fig_size)
        self.ax = self.fig.add_subplot(111, projection="3d")
        self.ax.set_title("Animation of Hand & Object (Frame 0)" + (" [Mirrored]" if self.is_mirrored else ""))
        self.ax.set_xlim([-0.5, 0.5])
        self.ax.set_ylim([-0.5, 0.5])
        self.ax.set_zlim([-0.5, 0.5])
        self.ax.set_xlabel("X")
        self.ax.set_ylabel("Y")
        self.ax.set_zlabel("Z")

        # 添加键盘事件处理
        self.fig.canvas.mpl_connect('key_press_event', self._on_key_press)

        # 初始化散点图对象
        self.hand_scatter = self.ax.scatter([], [], [], color="red", s=20, label="Hand Vertices")
        self.wrist_scatter = self.ax.scatter([], [], [], color="magenta", s=50, marker="o", label="Wrist")
        self.obj_scatter = self.ax.scatter([], [], [], color="blue", s=2, label="Object Points")
        self.obj_center_scatter = self.ax.scatter([], [], [], color="green", s=50, marker="*", label="Object Center")
        self.time_text = self.ax.text2D(0.05, 0.95, "", transform=self.ax.transAxes)

        # 初始化手指关节的 scatter，对每个关节段、每根手指分别创建一个 scatter 对象
        self.finger_scatter_dict = {seg: {} for seg in self.finger_segments}
        for seg in self.finger_segments:
            for i, finger in enumerate(self.finger_order):
                color = self.gradients[seg][i]
                # 修改 marker 为 "s"（正方形），并将大小 s 调大到 150
                self.finger_scatter_dict[seg][finger] = self.ax.scatter([], [], [], color=color, s=150,
                                                                        marker="s",
                                                                        label=f"{finger} {seg}" if seg == "tip" and i == 0 else None)
        self.ax.legend()

    def init_animation(self):
        """
        动画初始化函数：将所有图形对象置为空状态
        """
        # 清空手部顶点、腕部、物体等 scatter 数据
        self.hand_scatter._offsets3d = ([], [], [])
        self.wrist_scatter._offsets3d = ([], [], [])
        self.obj_scatter._offsets3d = ([], [], [])
        self.obj_center_scatter._offsets3d = ([], [], [])
        self.time_text.set_text("")
        # 同时将所有手指关节 scatter 清空
        for seg in self.finger_scatter_dict:
            for finger in self.finger_scatter_dict[seg]:
                self.finger_scatter_dict[seg][finger]._offsets3d = ([], [], [])
        return (self.hand_scatter, self.wrist_scatter,
                self.obj_scatter, self.obj_center_scatter, self.time_text)

    def update_finger_joints(self, frame):
        """
        根据当前帧，更新手指各关节的 scatter 对象
        """
        for seg, keys in self.finger_segments.items():
            for finger in self.finger_order:
                key = f"{finger}_{seg}"
                # 使用固定中心偏移量
                point = self.mano_joints[key][frame]
                scatter_obj = self.finger_scatter_dict[seg][finger]
                scatter_obj._offsets3d = ([point[0]], [point[1]], [point[2]])

    def _on_key_press(self, event):
        """
        处理键盘事件
        """
        if event.key == ' ':
            self.is_paused = not self.is_paused
            if self.is_paused:
                self.ax.set_title(f"Animation of Hand & Object (Frame {self.anim.frame_seq.index}) [Paused]" + (" [Mirrored]" if self.is_mirrored else ""))
            else:
                self.ax.set_title(f"Animation of Hand & Object (Frame {self.anim.frame_seq.index})" + (" [Mirrored]" if self.is_mirrored else ""))

    def update_frame(self, frame):
        """
        更新指定帧的绘图数据
        使得第一帧中物体和手的中间位置被居中，后续帧保持原始相对运动。
        """
        # 如果动画暂停，保持当前帧
        if self.is_paused:
            return (self.hand_scatter, self.wrist_scatter,
                    self.obj_scatter, self.obj_center_scatter,
                    self.time_text, self.hand_arrow, self.object_arrow)

        # 提取当前帧数据
        current_hand_verts = self.rhand_verts[frame]
        current_wrist = self.rhand_wrist[frame]
        current_obj_pc = self.object_pc[frame]
        current_obj_center = self.object_transl[frame]

        idx_hand = np.linspace(0, current_hand_verts.shape[0] - 1, self.sample_hand_points, dtype=int)
        idx_obj = np.linspace(0, current_obj_pc.shape[0] - 1, self.sample_obj_points, dtype=int)
        hand_points = current_hand_verts[idx_hand]
        obj_points = current_obj_pc[idx_obj]

        self.hand_scatter._offsets3d = (hand_points[:, 0], hand_points[:, 1], hand_points[:, 2])
        self.wrist_scatter._offsets3d = ([current_wrist[0]], [current_wrist[1]], [current_wrist[2]])
        self.obj_scatter._offsets3d = (obj_points[:, 0], obj_points[:, 1], obj_points[:, 2])
        self.obj_center_scatter._offsets3d = ([current_obj_center[0]], [current_obj_center[1]], [current_obj_center[2]])

        # 移除旧箭头
        if self.hand_arrow is not None:
            self.hand_arrow.remove()
        if self.object_arrow is not None:
            self.object_arrow.remove()

        current_hand_orient = self.hand_rot[frame]
        current_hand_transl = self.hand_transl[frame]
        current_obj_orient = self.object_global_orient[frame]
        hand_norm = np.linalg.norm(current_hand_orient)
        hand_dir = current_hand_orient / hand_norm if hand_norm > 1e-6 else np.array([0, 0, 0])
        object_norm = np.linalg.norm(current_obj_orient)
        object_dir = current_obj_orient / object_norm if object_norm > 1e-6 else np.array([0, 0, 0])

        self.hand_arrow = self.ax.quiver(
            current_hand_transl[0], current_hand_transl[1], current_hand_transl[2],
            hand_dir[0], hand_dir[1], hand_dir[2],
            color='magenta', pivot='tail', length=self.arrow_length
        )
        self.object_arrow = self.ax.quiver(
            current_obj_center[0], current_obj_center[1], current_obj_center[2],
            object_dir[0], object_dir[1], object_dir[2],
            color='green', pivot='tail', length=self.arrow_length
        )

        self.update_finger_joints(frame)
        self.time_text.set_text(f"Frame: {frame}/{self.T - 1}")
        self.ax.set_title(f"Animation of Hand & Object (Frame {frame})" + (" [Mirrored]" if self.is_mirrored else ""))
        return (self.hand_scatter, self.wrist_scatter,
                self.obj_scatter, self.obj_center_scatter,
                self.time_text, self.hand_arrow, self.object_arrow)

    def start_animation(self):
        """
        配置图形界面并启动动画
        """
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
        # 若需要将动画保存为视频，可取消下面注释：
        # self.anim.save("hand_object_animation.mp4", fps=5, extra_args=['-vcodec', 'libx264'])

def parse_args():
    parser = argparse.ArgumentParser(description='Hand-Object Interaction Visualization')
    parser.add_argument('--data_path', type=str, required=True,
                      help='Path to search for .npy files')
    parser.add_argument('--assets_root', type=str, default='assets',
                      help='Root path for assets (MANO models and object models)')
    parser.add_argument('--continuous', action='store_true',
                      help='Enable continuous viewing mode')
    parser.add_argument('--mirrored_only', action='store_true',
                      help='Only show mirrored data')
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

    # 4. 如果启用了镜像数据筛选，过滤出镜像数据
    if args.mirrored_only:
        mirrored_npy_list = []
        for npy_path in npy_list:
            data = load_npy_data(str(npy_path))
            if data.get('is_mirrored', False):
                mirrored_npy_list.append(npy_path)
        if not mirrored_npy_list:
            print("没有找到镜像数据。")
            sys.exit(1)
        npy_list = mirrored_npy_list

    if args.continuous:
        # 连续观看模式
        while True:
            # 随机选择一个文件
            npy_path = np.random.choice(npy_list)
            print(f"正在加载：{npy_path}")
            data = load_npy_data(str(npy_path))

            # 创建动画器实例
            animator = HandObjectAnimator(
                data,
                root_path=assets_root,
                sample_obj_points=2048,
                sample_hand_points=1024,
                fig_size=(10, 8),
                animation_interval=200,
                arrow_length=0.1,
            )
            animator.start_animation()
    else:
        # 列表展示并让用户选择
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

        # 创建动画器实例
        animator = HandObjectAnimator(
            data,
            root_path=assets_root,
            sample_obj_points=2048,
            sample_hand_points=1024,
            fig_size=(10, 8),
            animation_interval=200,
            arrow_length=0.1,
        )
        animator.start_animation()