import os
import yaml
from typing import List, Tuple
from multiprocessing import Pool
from tqdm import tqdm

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

def _load_yaml(path):
    """加载YAML文件"""
    with open(path, 'r') as f:
        return yaml.load(f, Loader=yaml.FullLoader)

def get_hand_side(data_root: str, subject_folder: str, scene_folder: str) -> str:
    """
    获取手的左右信息

    Args:
        data_root: 数据根目录
        subject_folder: subject文件夹名
        scene_folder: scene文件夹名

    Returns:
        手的左右信息 ('left' 或 'right')
    """
    meta_path = os.path.join(data_root, subject_folder, scene_folder, 'meta.yml')
    meta = _load_yaml(meta_path)
    # 读取mano_sides字段并取第0个元素
    hand_side = meta['mano_sides'][0]
    return hand_side

def process_folder(data_root: str, output_root: str, subject: str, scene: str, camera: str):
    """
    处理单个文件夹，提取手的左右信息并保存

    Args:
        data_root: 输入数据根目录
        output_root: 输出数据根目录
        subject: subject文件夹名
        scene: scene文件夹名
        camera: camera文件夹名
    """
    try:
        # 获取手的左右信息
        hand_side = get_hand_side(data_root, subject, scene)

        # 创建输出路径
        output_path = os.path.join(data_root, output_root, subject, scene, camera)
        os.makedirs(output_path, exist_ok=True)

        # 保存手的左右信息到文件
        with open(os.path.join(output_path, 'hand_side.txt'), 'w') as f:
            f.write(hand_side)

        return True
    except Exception as e:
        print(f"处理 {subject}/{scene}/{camera} 时出错: {e}")
        return False

def process_folder_wrapper(args):
    """
    进程池包装函数
    """
    data_root, output_root, subject, scene, camera = args
    return process_folder(data_root, output_root, subject, scene, camera)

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
        num_workers = os.cpu_count()

    print(f"开始并发处理 {total} 个文件夹，使用 {num_workers} 个进程...")

    # 准备参数
    process_args = [(data_root, output_root, subject, scene, camera)
                   for subject, scene, camera in folders]

    # 创建进程池并执行处理
    with Pool(num_workers) as pool:
        results = list(tqdm(
            pool.imap_unordered(process_folder_wrapper, process_args),
            total=total,
            desc="提取手的左右信息进度"
        ))

    # 统计处理结果
    success_count = sum(1 for r in results if r)
    fail_count = total - success_count

    print(f"\n处理完成！成功: {success_count}, 失败: {fail_count}")

if __name__ == "__main__":
    # 示例使用
    data_root = "/root/project/embodied_ai/datasets/dexycb"
    output_root = "pipeline_data"  # 输出目录
    process_all_folders(data_root, output_root, num_workers=os.cpu_count())