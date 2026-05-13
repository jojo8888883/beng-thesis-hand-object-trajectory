import os
import yaml
import shutil
from typing import List, Tuple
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

_YCB_CLASSES = {
    1: '002_master_chef_can',  2: '003_cracker_box',      3: '004_sugar_box',
    4: '005_tomato_soup_can',  5: '006_mustard_bottle',   6: '007_tuna_fish_can',
    7: '008_pudding_box',      8: '009_gelatin_box',      9: '010_potted_meat_can',
    10: '011_banana',          11: '019_pitcher_base',    12: '021_bleach_cleanser',
    13: '024_bowl',            14: '025_mug',             15: '035_power_drill',
    16: '036_wood_block',      17: '037_scissors',        18: '040_large_marker',
    19: '051_large_clamp',     20: '052_extra_large_clamp',21: '061_foam_brick',
}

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

def _load_yaml(path):
    """加载YAML文件"""
    with open(path, 'r') as f:
        return yaml.load(f, Loader=yaml.FullLoader)

def get_object_info(data_root: str, subject_folder: str, scene_folder: str) -> Tuple[str, str]:
    """获取物体信息"""
    meta_path = os.path.join(data_root, subject_folder, scene_folder, 'meta.yml')
    meta = _load_yaml(meta_path)
    ycb_id = meta['ycb_ids'][meta['ycb_grasp_ind']]
    cls = _YCB_CLASSES[ycb_id]
    # 使用相对路径
    obj_path = os.path.join('models', cls, 'textured_simple.obj')
    return cls, obj_path

def get_camera_intrinsic(data_root: str, subject_folder: str, scene_folder: str, camera_folder: str) -> np.ndarray:
    """获取相机内参"""
    intrinsics_path = os.path.join(data_root, 'calibration', f'intrinsics', f'{camera_folder}_640x480.yml')
    intrinsics = _load_yaml(intrinsics_path)

    # 从YAML中提取RGB相机内参
    color_intrinsics = intrinsics['color']
    fx = color_intrinsics['fx']
    fy = color_intrinsics['fy']
    ppx = color_intrinsics['ppx']
    ppy = color_intrinsics['ppy']

    # 构建3x3内参矩阵
    K = np.array([
        [fx, 0.0, ppx],
        [0.0, fy, ppy],
        [0.0, 0.0, 1.0]
    ], dtype=np.float64)  # 使用float64以保持精度

    return K

def process_folder(data_root: str, output_root: str, subject: str, scene: str, camera: str):
    """
    处理单个文件夹

    Args:
        data_root: 输入数据根目录
        output_root: 输出数据根目录
        subject: subject文件夹名
        scene: scene文件夹名
        camera: camera文件夹名
    """
    # 创建输出目录结构
    output_path = os.path.join(data_root, output_root, subject, scene, camera)
    os.makedirs(output_path, exist_ok=True)
    os.makedirs(os.path.join(output_path, 'rgb'), exist_ok=True)

    # 获取源文件夹路径
    source_path = os.path.join(data_root, subject, scene, camera)

    # 处理RGB图像
    for file in os.listdir(source_path):
        if file.startswith('color_') and file.endswith('.jpg'):
            frame_num = file[6:-4]  # 提取帧号
            source_file = os.path.join(source_path, file)
            target_file = os.path.join(output_path, 'rgb', f'frame_{frame_num}.png')
            if not os.path.exists(target_file):
                shutil.copy2(source_file, target_file)  # 使用copy2保留文件元数据

    # 处理深度图像
    depth_source = os.path.join(source_path, 'aligned_depth_to_color_000000.png')
    depth_target = os.path.join(output_path, 'depth_000000.png')
    if not os.path.exists(depth_target):
        shutil.copy2(depth_source, depth_target)  # 使用copy2保留文件元数据

    # 获取并保存物体信息（使用相对路径）
    obj_name, obj_path = get_object_info(data_root, subject, scene)
    with open(os.path.join(output_path, 'cad.info'), 'w') as f:
        f.write(obj_path)

    # 获取并保存相机内参（使用科学计数法格式）
    cam_K = get_camera_intrinsic(data_root, subject, scene, camera)
    np.savetxt(os.path.join(output_path, 'cam_K.txt'), cam_K, fmt='%.15e', delimiter=' ')

def process_folder_wrapper(args):
    """
    进程池包装函数
    """
    try:
        data_root, output_root, subject, scene, camera = args
        process_folder(data_root, output_root, subject, scene, camera)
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

    if num_workers is None:
        num_workers = cpu_count()

    print(f"开始并发处理 {total} 个文件夹，使用 {num_workers} 个进程...")

    # 准备参数
    process_args = [(data_root, output_root, subject, scene, camera)
                   for subject, scene, camera in folders]

    # 创建进程池并执行处理
    with Pool(num_workers) as pool:
        results = list(tqdm(
            pool.imap_unordered(process_folder_wrapper, process_args),
            total=total,
            desc="处理进度"
        ))

    # 统计处理结果
    success_count = sum(1 for r in results if r)
    fail_count = total - success_count

    print(f"\n处理完成！成功: {success_count}, 失败: {fail_count}")

    # 生成meta.info文件
    print("\n生成meta.info文件...")
    meta_info_path = os.path.join(data_root, output_root, 'meta.info')
    with open(meta_info_path, 'w') as f:
        for subject, scene, camera in folders:
            # 写入相对路径
            relative_path = os.path.join(subject, scene, camera)
            f.write(f"{relative_path}\n")

    print(f"meta.info文件已生成: {meta_info_path}")
    print("该文件可用于dav_runner.py和demo_depth.py的处理流程")

if __name__ == "__main__":
    # 示例使用
    data_root = "/root/project/embodied_ai/datasets/dexycb"
    output_root = "pipeline_data"  # 请替换为实际的输出目录
    process_all_folders(data_root, output_root, num_workers=os.cpu_count())  # 可以根据需要调整进程数
