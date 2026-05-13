import os
import sys
import argparse
from pathlib import Path
import numpy as np
import random

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
print(sys.path)

from data_preprocess.dexycb_extract import SequenceConverter, _YCB_CLASSES
from hoipt_visualization import HandObjectAnimator, load_npy_data
from perturb_visualization import HandObjectAnimator as PerturbedHandObjectAnimator
from data_preprocess.perturb import Perturbation

def process_single_sequence(data_root, subject_folder, scene_folder, camera_folder, output_root='extracted_gt_data',
                          use_extrinsic=True, use_mirror=True):
    """
    处理单条时序数据

    Args:
        data_root: dexYCB数据根目录
        subject_folder: 受试者文件夹名称
        scene_folder: 场景文件夹名称
        camera_folder: 相机文件夹名称
        output_root: 输出根目录
        use_extrinsic: 是否使用外参进行世界坐标系变换
        use_mirror: 是否启用镜像功能
    """
    # 创建输出目录
    os.makedirs(output_root, exist_ok=True)

    # 处理数据
    conv = SequenceConverter(data_root, subject_folder, scene_folder, camera_folder,
                           use_extrinsic=use_extrinsic, use_mirror=use_mirror)
    seq_data = conv.process_sequence()

    # 保存数据
    out_path = os.path.join(output_root, "hoipt.npy")
    np.save(out_path, seq_data)
    print(f"数据已保存到: {out_path}")

    return out_path

def visualize_sequence(data_path, assets_root):
    """
    可视化处理后的时序数据

    Args:
        data_path: 处理后的数据文件路径
        assets_root: 资源根目录
    """
    # 加载数据
    data = load_npy_data(data_path)

    # 创建动画器实例
    animator = HandObjectAnimator(
        data,
        root_path=Path(assets_root),
        sample_obj_points=2048,
        sample_hand_points=1024,
        fig_size=(10, 8),
        animation_interval=200,
        arrow_length=0.1,
    )

    # 启动动画
    animator.start_animation()

def get_random_sequence(data_root, only_left_hand=False):
    """
    从数据根目录中随机选择一个序列

    Args:
        data_root: dexYCB数据根目录
        only_left_hand: 是否只选择左手数据

    Returns:
        tuple: (subject_folder, scene_folder, camera_folder)
    """
    # 获取所有subject文件夹
    subjects = [d for d in os.listdir(data_root) if os.path.isdir(os.path.join(data_root, d)) and 'subject' in d]
    if not subjects:
        raise ValueError(f"在 {data_root} 中没有找到任何subject文件夹")

    # 随机选择一个subject
    subject = random.choice(subjects)
    subject_path = os.path.join(data_root, subject)

    # 获取该subject下的所有scene文件夹
    scenes = [d for d in os.listdir(subject_path) if os.path.isdir(os.path.join(subject_path, d))]
    if not scenes:
        raise ValueError(f"在 {subject_path} 中没有找到任何scene文件夹")

    # 随机选择一个scene
    scene = random.choice(scenes)
    scene_path = os.path.join(subject_path, scene)

    # 获取该scene下的所有camera文件夹
    cameras = [d for d in os.listdir(scene_path) if os.path.isdir(os.path.join(scene_path, d))]
    if not cameras:
        raise ValueError(f"在 {scene_path} 中没有找到任何camera文件夹")

    # 如果启用了只选择左手数据
    if only_left_hand:
        valid_cameras = []
        for camera in cameras:
            # 读取meta.yml文件
            meta_path = os.path.join(scene_path, 'meta.yml')
            if not os.path.exists(meta_path):
                continue

            with open(meta_path, 'r') as f:
                import yaml
                meta = yaml.safe_load(f)
                # 检查是否为左手数据
                if 'mano_sides' in meta and meta['mano_sides'][0] == 'left':
                    valid_cameras.append(camera)

        if not valid_cameras:
            raise ValueError(f"在 {scene_path} 中没有找到任何左手数据")
        camera = random.choice(valid_cameras)
    else:
        camera = random.choice(cameras)

    return subject, scene, camera

def main():
    parser = argparse.ArgumentParser(description='处理并可视化单条dexYCB时序数据')
    parser.add_argument('--data-root', type=str, default='/home/elvin/Project/embodied_ai/dexterous_hand/ManipTrans/data/dexycb',
                      help='dexYCB数据根目录')
    parser.add_argument('--subject', type=str, default='20200709-subject-01',
                      help='受试者文件夹名称，例如：20200709-subject-01')
    parser.add_argument('--scene', type=str, default='20200709_144202',
                      help='场景文件夹名称')
    parser.add_argument('--camera', type=str, default='932122062010',
                      help='相机文件夹名称')
    parser.add_argument('--output-root', type=str, default='test_extracted_gt_data',
                      help='输出根目录')
    parser.add_argument('--assets-root', type=str, default='assets',
                      help='资源根目录')
    parser.add_argument('--random', action='store_true',
                      help='是否随机选择一个序列进行处理')
    parser.add_argument('--seed', type=int, default=None,
                      help='随机种子，用于复现随机选择的序列')
    parser.add_argument('--no-extrinsic', action='store_true',
                      help='是否禁用外参变换（默认启用）')
    parser.add_argument('--no-mirror', action='store_true',
                      help='是否禁用镜像功能（默认启用）')
    parser.add_argument('--perturb', action='store_true',
                      help='是否对数据进行扰动处理')
    parser.add_argument('--only-left-hand', action='store_true',
                      help='是否只选择左手数据（仅在随机模式下有效）')

    args = parser.parse_args()

    # 检查输入参数
    if not os.path.exists(args.data_root):
        print(f"错误：数据根目录 {args.data_root} 不存在")
        sys.exit(1)

    if not os.path.exists(args.assets_root):
        print(f"错误：资源目录 {args.assets_root} 不存在")
        sys.exit(1)

    # 如果启用了随机选择
    if args.random:
        print("正在随机选择一个序列...")
        # 设置随机种子
        if args.seed is not None:
            random.seed(args.seed)
            np.random.seed(args.seed)
            print(f"使用随机种子: {args.seed}")
        try:
            subject, scene, camera = get_random_sequence(args.data_root, only_left_hand=args.only_left_hand)
            print(f"随机选择的序列: {subject}/{scene}/{camera}")
        except ValueError as e:
            print(f"错误：{str(e)}")
            sys.exit(1)
    else:
        subject, scene, camera = args.subject, args.scene, args.camera

    # 处理数据
    print(f"正在处理数据: {subject}/{scene}/{camera}")
    print(f"使用外参变换: {not args.no_extrinsic}")
    print(f"使用镜像功能: {not args.no_mirror}")

    data_path = process_single_sequence(
        args.data_root,
        subject,
        scene,
        camera,
        args.output_root,
        use_extrinsic=not args.no_extrinsic,
        use_mirror=not args.no_mirror
    )

    # 加载数据
    data = load_npy_data(data_path)

    # 如果启用了扰动处理
    if args.perturb:
        print("正在对数据进行扰动处理...")
        # 创建扰动器实例
        perturbator = Perturbation()

        # 定义扰动序列
        obj_perturb_seq = [
            ('rotate', {'params': {'strength': 0.1}}),  # 物体旋转扰动
            ('translate', {'params': {'strength': 0.05}}),  # 物体平移扰动
        ]

        hand_perturb_seq = [
            ('rotate', {'params': {'strength': 0.1}}),  # 手部旋转扰动
            ('translate', {'params': {'strength': 0.05}}),  # 手部平移扰动
        ]

        # 应用扰动
        perturbed_data = perturbator.perturb(data, obj_perturb_seq, hand_perturb_seq)

        # 保存扰动后的数据
        perturbed_data_path = data_path.replace('.npy', '_perturbed.npy')
        np.save(perturbed_data_path, perturbed_data)
        print(f"扰动后的数据已保存到: {perturbed_data_path}")

        # 使用扰动可视化器
        print("正在启动扰动数据可视化...")
        animator = PerturbedHandObjectAnimator(
            perturbed_data,
            root_path=Path(args.assets_root),
            sample_obj_points=2048,
            sample_hand_points=1024,
            fig_size=(20, 8),
            animation_interval=200,
            arrow_length=0.1,
        )
    else:
        # 使用原始可视化器
        print("正在启动原始数据可视化...")
        animator = HandObjectAnimator(
            data,
            root_path=Path(args.assets_root),
            sample_obj_points=2048,
            sample_hand_points=1024,
            fig_size=(10, 8),
            animation_interval=200,
            arrow_length=0.1,
        )

    animator.start_animation()

if __name__ == "__main__":
    main()