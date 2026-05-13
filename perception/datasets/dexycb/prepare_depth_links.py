import os
import yaml
import shutil
from typing import List, Tuple, Dict
import numpy as np
from multiprocessing import Pool, cpu_count
from tqdm import tqdm
import functools

# 定义默认的文件夹列表
SUBJECT_FOLDERS = [
    "20200709-subject-01/",
    "20200813-subject-02/",
    "20200820-subject-03/",
    "20200903-subject-04/",
    "20200908-subject-05/",
    "20200918-subject-06/",
    "20200928-subject-07/",
    "20201002-subject-08/",
    "20201015-subject-09/",
    "20201022-subject-10/"
]

CAMERA_FOLDERS = [
    "836212060125",
    "839512060362",
    "840412060917",
    "841412060263",
    "932122060857",
    "932122060861",
    "932122061900",
    "932122062010"
]

def collect_folders(data_root: str) -> List[Tuple[str, str, str]]:
    """
    收集所有有效的文件夹路径

    Args:
        data_root: 数据根目录路径

    Returns:
        包含(subject_folder, scene_folder, camera_folder)元组的列表
    """
    collected_folders = []

    # 遍历所有subject文件夹
    for subj in SUBJECT_FOLDERS:
        subj_path = os.path.join(data_root, subj)
        if not os.path.isdir(subj_path):
            continue

        # 遍历subject下的所有scene文件夹
        for scene in os.listdir(subj_path):
            scene_path = os.path.join(subj_path, scene)
            if not os.path.isdir(scene_path):
                continue

            # 遍历scene下的所有camera文件夹
            for cam in CAMERA_FOLDERS:
                cam_path = os.path.join(scene_path, cam)
                if not os.path.isdir(cam_path):
                    continue

                collected_folders.append((subj, scene, cam))

    return collected_folders


def create_depth_links(data_root: str, output_root: str, subject: str, scene: str, camera: str):
    """
    为指定文件夹创建深度图软链接

    Args:
        data_root: 输入数据根目录
        output_root: 输出数据根目录
        subject: subject文件夹名
        scene: scene文件夹名
        camera: camera文件夹名
    """
    # 源路径和目标路径
    source_path = os.path.join(data_root, subject, scene, camera)
    output_path = os.path.join(data_root, output_root, subject, scene, camera)

    # 创建depth_real目录
    depth_real_path = os.path.join(output_path, 'depth_real')
    os.makedirs(depth_real_path, exist_ok=True)

    # 查找所有的aligned_depth_to_color_*.png文件
    depth_files = [f for f in os.listdir(source_path) if f.startswith('aligned_depth_to_color_') and f.endswith('.png')]

    for depth_file in depth_files:
        # 获取帧号
        frame_num = depth_file[len('aligned_depth_to_color_'):-4]

        # 源文件完整路径
        source_file = os.path.join(source_path, depth_file)

        # 目标文件完整路径
        target_file = os.path.join(depth_real_path, f'frame_{frame_num}.png')

        # 创建软链接
        if not os.path.exists(target_file):
            # 使用相对路径创建软链接
            try:
                # 获取相对路径
                rel_path = os.path.relpath(source_file, os.path.dirname(target_file))
                os.symlink(rel_path, target_file)
            except Exception as e:
                print(f"为 {target_file} 创建软链接时出错: {e}")

def check_file_counts(data_root: str, output_root: str, subject: str, scene: str, camera: str) -> Dict[str, int]:
    """
    检查depth_real和rgb文件夹中的文件数量是否一致

    Args:
        data_root: 输入数据根目录
        output_root: 输出数据根目录
        subject: subject文件夹名
        scene: scene文件夹名
        camera: camera文件夹名
    Returns:
        包含检查结果的字典
    """
    result = {
        "status": 0,  # 0: 一致, 1: 不一致, -1: 路径不存在
        "rgb_count": 0,
        "depth_count": 0
    }

    # 构建路径
    output_path = os.path.join(data_root, output_root, subject, scene, camera)
    rgb_path = os.path.join(output_path, 'rgb')
    depth_real_path = os.path.join(output_path, 'depth_real')

    # 检查路径是否存在
    if not os.path.exists(rgb_path) or not os.path.exists(depth_real_path):
        result["status"] = -1
        return result

    # 计算文件数量
    rgb_files = [f for f in os.listdir(rgb_path) if f.endswith('.png')]
    depth_files = [f for f in os.listdir(depth_real_path) if f.endswith('.png')]

    result["rgb_count"] = len(rgb_files)
    result["depth_count"] = len(depth_files)

    # 检查是否一致
    if len(rgb_files) != len(depth_files):
        result["status"] = 1

    return result

def process_folder_wrapper(args):
    """
    进程池包装函数
    """
    try:
        data_root, output_root, subject, scene, camera = args
        create_depth_links(data_root, output_root, subject, scene, camera)
        return True
    except Exception as e:
        print(f"处理 {subject}/{scene}/{camera} 时出错: {e}")
        return False

def process_all_folders(data_root: str, output_root: str, num_workers: int = None):
    """
    并发处理所有收集到的文件夹

    Args:
        data_root: 输入数据根目录
        output_root: 输出数据根目录
        num_workers: 并发进程数，默认为CPU核心数
    """
    folders = collect_folders(data_root)
    total = len(folders)


    print(f"开始并发处理 {total} 个文件夹，使用 {num_workers} 个进程...")

    # 准备参数
    process_args = [(data_root, output_root, subject, scene, camera)
                   for subject, scene, camera in folders]

    # 创建进程池并执行处理
    with Pool(num_workers) as pool:
        results = list(tqdm(
            pool.imap_unordered(process_folder_wrapper, process_args),
            total=total,
            desc="创建深度图软链接进度"
        ))

    # 统计处理结果
    success_count = sum(1 for r in results if r)
    fail_count = total - success_count

    print(f"\n处理完成！成功: {success_count}, 失败: {fail_count}")

    # 检查文件数量是否一致
    print("\n开始检查depth_real和rgb文件夹中的文件数量是否一致...")
    mismatch_count = 0
    missing_count = 0

    for subject, scene, camera in tqdm(folders, desc="检查文件数量进度"):
        check_result = check_file_counts(data_root, output_root, subject, scene, camera)

        if check_result["status"] == 1:
            mismatch_count += 1
            print(f"警告: {subject}/{scene}/{camera} 的文件数量不一致！")
            print(f"  - RGB文件数: {check_result['rgb_count']}")
            print(f"  - 深度图文件数: {check_result['depth_count']}")
        elif check_result["status"] == -1:
            missing_count += 1
            print(f"错误: {subject}/{scene}/{camera} 的路径不存在！")

    print(f"\n检查完成！")
    print(f"总文件夹数: {total}")
    print(f"文件数量不一致: {mismatch_count}")
    print(f"路径不存在: {missing_count}")
    print(f"文件数量一致: {total - mismatch_count - missing_count}")

if __name__ == "__main__":
    # 示例使用
    data_root = "/root/project/embodied_ai/datasets/dexycb"
    output_root = "pipeline_data"  # 输出目录
    process_all_folders(data_root, output_root, num_workers=os.cpu_count())