#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

SUBJECT_PREFIX = '2020'
DEFAULT_RAW_ROOT = Path('./_DATA/paper_repro/dexycb/raw')
DEFAULT_TOOLKIT_ROOT = Path('./_DATA/paper_repro/dexycb/toolkit/dex-ycb-toolkit')
DEFAULT_PACKAGE_ROOT = Path('./_DATA/paper_repro/derived/perception_packages/dexycb')
DEFAULT_MANO_MODELS_ROOT = Path('./assets/mano_v1_2/models')

YCB_CLASSES = {
    1: '002_master_chef_can',
    2: '003_cracker_box',
    3: '004_sugar_box',
    4: '005_tomato_soup_can',
    5: '006_mustard_bottle',
    6: '007_tuna_fish_can',
    7: '008_pudding_box',
    8: '009_gelatin_box',
    9: '010_potted_meat_can',
    10: '011_banana',
    11: '019_pitcher_base',
    12: '021_bleach_cleanser',
    13: '024_bowl',
    14: '025_mug',
    15: '035_power_drill',
    16: '036_wood_block',
    17: '037_scissors',
    18: '040_large_marker',
    19: '051_large_clamp',
    20: '052_extra_large_clamp',
    21: '061_foam_brick',
}


def axis_angle_to_matrix(rotvec: np.ndarray) -> np.ndarray:
    theta = np.linalg.norm(rotvec)
    if theta < 1e-8:
        return np.eye(3, dtype=np.float32)
    axis = rotvec / theta
    x, y, z = axis.astype(np.float64)
    K = np.array([
        [0.0, -z, y],
        [z, 0.0, -x],
        [-y, x, 0.0],
    ], dtype=np.float64)
    I = np.eye(3, dtype=np.float64)
    R = I + np.sin(theta) * K + (1.0 - np.cos(theta)) * (K @ K)
    return R.astype(np.float32)


def import_torch_and_mano(toolkit_root: Path):
    import importlib
    import sys as _sys

    _sys.path.insert(0, str(toolkit_root))
    _sys.path.insert(0, str(toolkit_root / 'manopth'))
    torch = importlib.import_module('torch')
    ManoLayer = importlib.import_module('manopth.manolayer').ManoLayer
    OBJ = importlib.import_module('dex_ycb_toolkit.obj').OBJ
    return torch, ManoLayer, OBJ


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open('r', encoding='utf-8') as fh:
        return yaml.load(fh, Loader=yaml.FullLoader)


def build_sequence_id(sequence_name: str, camera_serial: str) -> str:
    safe = sequence_name.strip('/').replace('/', '__')
    return f'{safe}__{camera_serial}'


def find_frame_ids(camera_dir: Path) -> list[int]:
    frame_ids = sorted(
        int(path.stem.split('_')[-1])
        for path in camera_dir.glob('color_*.jpg')
        if path.is_file()
    )
    return frame_ids


def make_transform(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float32)
    T[:3, :3] = R.astype(np.float32)
    T[:3, 3] = t.astype(np.float32)
    return T


def hand_valid_from_label(pose_m: np.ndarray, joint_3d: np.ndarray) -> bool:
    return bool(np.any(pose_m != 0.0) and np.any(joint_3d != -1.0))


def object_valid_from_label(pose_y: np.ndarray) -> bool:
    return bool(np.any(pose_y != 0.0))


def export_sequence(args: argparse.Namespace) -> Path:
    raw_root = Path(args.raw_root).resolve()
    toolkit_root = Path(args.toolkit_root).resolve()
    package_root = Path(args.package_root).resolve()
    mano_models_root = Path(args.mano_models_root).resolve()
    sequence_name = args.sequence_name.strip('/')
    camera_serial = args.camera_serial

    sequence_dir = raw_root / sequence_name
    meta_path = sequence_dir / 'meta.yml'
    if not meta_path.exists():
        raise FileNotFoundError(f'missing meta.yml: {meta_path}')
    meta = load_yaml(meta_path)

    camera_dir = sequence_dir / camera_serial
    if not camera_dir.exists():
        raise FileNotFoundError(f'missing camera dir: {camera_dir}')

    calib_root = raw_root / 'calibration'
    intr_path = calib_root / 'intrinsics' / f'{camera_serial}_640x480.yml'
    if not intr_path.exists():
        raise FileNotFoundError(f'missing intrinsics: {intr_path}')
    intr = load_yaml(intr_path)['color']
    K = np.array([
        [intr['fx'], 0.0, intr['ppx']],
        [0.0, intr['fy'], intr['ppy']],
        [0.0, 0.0, 1.0],
    ], dtype=np.float32)

    ycb_ids = meta['ycb_ids']
    grasp_ind = int(meta['ycb_grasp_ind'])
    object_id = int(ycb_ids[grasp_ind])
    object_name = YCB_CLASSES[object_id]
    object_mesh_path = (raw_root / 'models' / object_name / 'textured_simple.obj').resolve()
    if not object_mesh_path.exists():
        raise FileNotFoundError(f'missing object mesh: {object_mesh_path}')

    mano_side = meta['mano_sides'][0]
    mano_calib_name = meta['mano_calib'][0]
    mano_calib_path = calib_root / f'mano_{mano_calib_name}' / 'mano.yml'
    if not mano_calib_path.exists():
        raise FileNotFoundError(f'missing mano calibration: {mano_calib_path}')
    mano_betas = np.array(load_yaml(mano_calib_path)['betas'], dtype=np.float32)

    torch, ManoLayer, OBJ = import_torch_and_mano(toolkit_root)
    mano_layer = ManoLayer(
        flat_hand_mean=False,
        ncomps=45,
        side=mano_side,
        mano_root=str(mano_models_root),
        use_pca=True,
    )
    mano_layer = mano_layer.cpu()
    obj = OBJ(str(object_mesh_path))
    object_vertices = obj.v.astype(np.float32)

    frame_ids = find_frame_ids(camera_dir)
    if not frame_ids:
        raise RuntimeError(f'no color frames found under: {camera_dir}')

    num_frames = len(frame_ids)
    cam_T_wrist = np.repeat(np.eye(4, dtype=np.float32)[None, :, :], num_frames, axis=0)
    mano_pose = np.zeros((num_frames, 48), dtype=np.float32)
    hand_joints_3d = np.full((num_frames, 21, 3), -1.0, dtype=np.float32)
    hand_pcd = np.zeros((num_frames, 778, 3), dtype=np.float32)
    hand_valid_mask = np.zeros((num_frames,), dtype=bool)

    cam_T_object = np.repeat(np.eye(4, dtype=np.float32)[None, :, :], num_frames, axis=0)
    object_pcd = np.zeros((num_frames, object_vertices.shape[0], 3), dtype=np.float32)
    object_valid_mask = np.zeros((num_frames,), dtype=bool)
    depth_valid_mask = np.zeros((num_frames,), dtype=bool)

    for out_idx, frame_id in enumerate(frame_ids):
        label_path = camera_dir / f'labels_{frame_id:06d}.npz'
        depth_path = camera_dir / f'aligned_depth_to_color_{frame_id:06d}.png'
        if not label_path.exists():
            raise FileNotFoundError(f'missing label file: {label_path}')
        label = np.load(label_path)
        pose_y_all = np.array(label['pose_y'], dtype=np.float32)
        pose_y = pose_y_all[grasp_ind]
        pose_m = np.array(label['pose_m'], dtype=np.float32).reshape(-1)[0:51]
        joints = np.array(label['joint_3d'], dtype=np.float32).reshape(-1, 21, 3)[0]

        depth_valid_mask[out_idx] = depth_path.exists()

        if hand_valid_from_label(pose_m, joints):
            rotvec = pose_m[:3]
            transl_m = pose_m[48:51] / 1000.0
            cam_T_wrist[out_idx] = make_transform(axis_angle_to_matrix(rotvec), transl_m)
            mano_pose[out_idx] = pose_m[:48]
            hand_joints_3d[out_idx] = joints
            hand_valid_mask[out_idx] = True

            pose_tensor = torch.from_numpy(pose_m[:48]).float().unsqueeze(0)
            betas_tensor = torch.from_numpy(mano_betas).float().unsqueeze(0)
            transl_tensor = torch.from_numpy(pose_m[48:51]).float().unsqueeze(0)
            with torch.no_grad():
                verts, _ = mano_layer(pose_tensor, betas_tensor, transl_tensor)
            hand_pcd[out_idx] = (verts.squeeze(0).cpu().numpy() / 1000.0).astype(np.float32)

        if object_valid_from_label(pose_y):
            R = pose_y[:, :3]
            t = pose_y[:, 3]
            cam_T_object[out_idx] = make_transform(R, t)
            object_pcd[out_idx] = (object_vertices @ R.T + t[None, :]).astype(np.float32)
            object_valid_mask[out_idx] = True

    sequence_id = build_sequence_id(sequence_name, camera_serial)
    out_dir = package_root / sequence_id
    out_dir.mkdir(parents=True, exist_ok=True)

    image_width = int(intr.get('width', 640)) if 'width' in intr else 640
    image_height = int(intr.get('height', 480)) if 'height' in intr else 480

    manifest = {
        'source_line': 'dexycb',
        'sequence_id': sequence_id,
        'source_dataset': 'DexYCB',
        'sequence_name': sequence_name,
        'camera_serial': camera_serial,
        'object_name': object_name,
        'object_id': object_id,
        'object_mesh_path': str(object_mesh_path),
        'num_frames': num_frames,
        'image_width': image_width,
        'image_height': image_height,
        'units': 'meter',
        'coord_system': 'camera',
        'rgb_dir': str(camera_dir),
        'depth_dir': str(camera_dir),
        'rgb_pattern': 'color_{frame:06d}.jpg',
        'depth_pattern': 'aligned_depth_to_color_{frame:06d}.png',
        'has_gt': True,
        'has_dense_depth': True,
        'camera_file': 'camera.npz',
        'hand_file': 'hand.npz',
        'object_file': 'object.npz',
        'points_file': 'points.npz',
    }
    (out_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding='utf-8')

    np.savez_compressed(
        out_dir / 'camera.npz',
        K=K.reshape(1, 3, 3),
        frame_ids=np.array(frame_ids, dtype=np.int32),
        image_size=np.array([image_width, image_height], dtype=np.int32),
    )
    np.savez_compressed(
        out_dir / 'hand.npz',
        cam_T_wrist=cam_T_wrist,
        mano_pose=mano_pose,
        mano_shape=mano_betas,
        hand_joints_3d=hand_joints_3d,
        hand_valid_mask=hand_valid_mask,
        mano_side=np.array(mano_side),
    )
    np.savez_compressed(
        out_dir / 'object.npz',
        cam_T_object=cam_T_object,
        object_valid_mask=object_valid_mask,
        object_name=np.array(object_name),
        object_id=np.array(object_id, dtype=np.int32),
    )
    np.savez_compressed(
        out_dir / 'points.npz',
        hand_pcd=hand_pcd,
        object_pcd=object_pcd,
        depth_valid_mask=depth_valid_mask,
    )
    return out_dir


def main() -> None:
    ap = argparse.ArgumentParser(description='Export one DexYCB sequence view to PIOM-ready perception package')
    ap.add_argument('--raw_root', default=str(DEFAULT_RAW_ROOT))
    ap.add_argument('--toolkit_root', default=str(DEFAULT_TOOLKIT_ROOT))
    ap.add_argument('--package_root', default=str(DEFAULT_PACKAGE_ROOT))
    ap.add_argument('--mano_models_root', default=str(DEFAULT_MANO_MODELS_ROOT))
    ap.add_argument('--sequence_name', required=True, help='Example: 20200709-subject-01/20200709_141841')
    ap.add_argument('--camera_serial', required=True, help='Example: 932122060861')
    args = ap.parse_args()

    out_dir = export_sequence(args)
    print(out_dir)


if __name__ == '__main__':
    main()
