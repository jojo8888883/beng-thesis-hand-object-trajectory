#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import yaml


DEFAULT_SCENE_ROOT = Path('./_DATA/paper_repro/dexycb/derived/hamer_scenes')
DEFAULT_OUTPUT_ROOT = Path('./_DATA/paper_repro/dexycb/derived/hamer_hand_sequences')
DEFAULT_RAW_ROOT = Path('./_DATA/paper_repro/dexycb/raw')
HAMER_DEFAULT_FOCAL_LENGTH = 5000.0
HAMER_IMAGE_SIZE = 256.0


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description='Export HaMeR raw outputs to a structured DexYCB hand trajectory file')
    ap.add_argument('--scene_dir', required=True)
    ap.add_argument('--output_root', default=str(DEFAULT_OUTPUT_ROOT))
    ap.add_argument('--raw_root', default=str(DEFAULT_RAW_ROOT))
    ap.add_argument('--skip_existing', action='store_true')
    return ap.parse_args()


def load_pred_item(raw_path: Path) -> dict:
    raw = np.load(raw_path, allow_pickle=True)
    if 'pred_dump' not in raw.files:
        raise KeyError(f'expected pred_dump in {raw_path}, got keys={list(raw.files)}')
    pred_dump = raw['pred_dump']
    if len(pred_dump) == 0:
        raise ValueError(f'empty pred_dump in {raw_path}')
    item = pred_dump[0]
    if hasattr(item, 'item') and not isinstance(item, dict):
        item = item.item()
    if not isinstance(item, dict):
        raise TypeError(f'pred_dump[0] is not dict-like in {raw_path}: {type(item)}')
    return item


def load_yaml(path: Path) -> dict:
    with path.open('r', encoding='utf-8') as fh:
        return yaml.load(fh, Loader=yaml.FullLoader)


def load_camera_K(raw_root: Path, camera_serial: str) -> np.ndarray:
    intrinsics_path = raw_root / 'calibration' / 'intrinsics' / f'{camera_serial}_640x480.yml'
    if not intrinsics_path.exists():
        raise FileNotFoundError(f'missing intrinsics: {intrinsics_path}')
    intrinsics = load_yaml(intrinsics_path).get('color', {})
    fx = float(intrinsics['fx'])
    fy = float(intrinsics['fy'])
    ppx = float(intrinsics['ppx'])
    ppy = float(intrinsics['ppy'])
    return np.array([
        [fx, 0.0, ppx],
        [0.0, fy, ppy],
        [0.0, 0.0, 1.0],
    ], dtype=np.float32)


def convert_hamer_full_cam_to_metric(pred_cam_t_full: np.ndarray, K: np.ndarray, image_width: int, image_height: int) -> tuple[np.ndarray, float, float]:
    metric_cam_t = np.asarray(pred_cam_t_full, dtype=np.float32).reshape(3).copy()
    scaled_focal_length = float(HAMER_DEFAULT_FOCAL_LENGTH / HAMER_IMAGE_SIZE * max(image_width, image_height))
    camera_focal_metric = float((float(K[0, 0]) + float(K[1, 1])) / 2.0)
    metric_cam_t[2] = metric_cam_t[2] * (camera_focal_metric / scaled_focal_length)
    return metric_cam_t, scaled_focal_length, camera_focal_metric


def rotmat_to_axis_angle(rotmat: np.ndarray) -> np.ndarray:
    rotvec, _ = cv2.Rodrigues(rotmat.astype(np.float64))
    return rotvec.reshape(3).astype(np.float32)


def main() -> None:
    args = parse_args()
    scene_dir = Path(args.scene_dir).resolve()
    output_root = Path(args.output_root).resolve()
    raw_root = Path(args.raw_root).resolve()
    manifest_path = scene_dir / 'scene_manifest.json'
    if not manifest_path.exists():
        raise FileNotFoundError(f'missing scene_manifest.json: {manifest_path}')

    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    raw_dir = scene_dir / 'hamer_raw_output'
    if not raw_dir.exists():
        raise FileNotFoundError(f'missing hamer_raw_output: {raw_dir}')

    frame_ids = [int(x) for x in manifest['frame_ids']]
    num_frames = len(frame_ids)
    sequence_id = str(manifest['sequence_id'])
    image_width = int(manifest['image_width'])
    image_height = int(manifest['image_height'])
    camera_serial = str(manifest['camera_serial'])
    K = load_camera_K(raw_root, camera_serial)
    out_path = output_root / f'{sequence_id}.npz'

    if args.skip_existing and out_path.exists():
        print(out_path)
        print(json.dumps({'status': 'skipped_existing'}, ensure_ascii=False))
        return

    cam_T_wrist = np.repeat(np.eye(4, dtype=np.float32)[None, :, :], num_frames, axis=0)
    mano_pose = np.zeros((num_frames, 48), dtype=np.float32)
    mano_shape = np.zeros((num_frames, 10), dtype=np.float32)
    hand_joints_3d = np.zeros((num_frames, 21, 3), dtype=np.float32)
    hand_pcd = np.zeros((num_frames, 778, 3), dtype=np.float32)
    hand_valid_mask = np.zeros((num_frames,), dtype=bool)
    raw_pred_cam_t_full = np.zeros((num_frames, 3), dtype=np.float32)

    hamer_scaled_focal_length = float(HAMER_DEFAULT_FOCAL_LENGTH / HAMER_IMAGE_SIZE * max(image_width, image_height))
    camera_focal_metric = float((float(K[0, 0]) + float(K[1, 1])) / 2.0)
    camera_z_scale = float(camera_focal_metric / hamer_scaled_focal_length)

    for i, frame_id in enumerate(frame_ids):
        raw_path = raw_dir / f'frame_{frame_id:06d}_raw.npz'
        if not raw_path.exists():
            continue
        item = load_pred_item(raw_path)
        pred_mano_params = item.get('pred_mano_params')
        if not isinstance(pred_mano_params, dict):
            raise TypeError(f'pred_mano_params missing or invalid in {raw_path}')
        if 'pred_keypoints_3d' not in item:
            raise KeyError(f'pred_keypoints_3d missing in {raw_path}; rerun hamer_bbox_side_runner.py with updated raw output contract')

        global_orient = np.asarray(pred_mano_params['global_orient'], dtype=np.float32).reshape(-1, 3, 3)
        hand_pose_rotmats = np.asarray(pred_mano_params['hand_pose'], dtype=np.float32).reshape(-1, 3, 3)
        betas = np.asarray(pred_mano_params['betas'], dtype=np.float32).reshape(-1)[:10]
        pred_cam_t_full = np.asarray(item['pred_cam_t_full'], dtype=np.float32).reshape(3)
        metric_cam_t, _, _ = convert_hamer_full_cam_to_metric(pred_cam_t_full, K, image_width, image_height)
        pred_vertices = np.asarray(item['pred_vertices'], dtype=np.float32).reshape(-1, 3)
        pred_keypoints_3d = np.asarray(item['pred_keypoints_3d'], dtype=np.float32).reshape(-1, 3)

        pose_aa = np.concatenate(
            [rotmat_to_axis_angle(global_orient[0])] + [rotmat_to_axis_angle(x) for x in hand_pose_rotmats],
            axis=0,
        )

        cam_T_wrist[i, :3, :3] = global_orient[0]
        cam_T_wrist[i, :3, 3] = metric_cam_t / 1000.0
        mano_pose[i] = pose_aa
        mano_shape[i] = betas
        hand_joints_3d[i] = pred_keypoints_3d + metric_cam_t[None, :]
        hand_pcd[i] = pred_vertices + metric_cam_t[None, :]
        hand_valid_mask[i] = True
        raw_pred_cam_t_full[i] = pred_cam_t_full

    output_root.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        sequence_id=np.array(sequence_id),
        sequence_name=np.array(manifest['sequence_name']),
        camera_serial=np.array(camera_serial),
        frame_ids=np.array(frame_ids, dtype=np.int32),
        num_frames=np.array(num_frames, dtype=np.int32),
        cam_T_wrist=cam_T_wrist,
        mano_pose=mano_pose,
        mano_shape=mano_shape,
        hand_joints_3d=hand_joints_3d,
        hand_pcd=hand_pcd,
        hand_valid_mask=hand_valid_mask,
        mano_side=np.array(manifest['hand_side']),
        raw_pred_cam_t_full=raw_pred_cam_t_full,
        camera_K=K,
        hamer_scaled_focal_length=np.array(hamer_scaled_focal_length, dtype=np.float32),
        camera_focal_metric=np.array(camera_focal_metric, dtype=np.float32),
        camera_z_scale=np.array(camera_z_scale, dtype=np.float32),
        cam_t_conversion=np.array('keep_xy_rescale_z_by_camera_focal_over_hamer_scaled_focal'),
        source_scene_dir=np.array(str(scene_dir)),
        source_raw_dir=np.array(str(raw_dir)),
        source_bbox_file=np.array(str(scene_dir / manifest['bbox_file'])),
        source_side_file=np.array(str(scene_dir / manifest['side_file'])),
        generated_at_utc=np.array(datetime.now(timezone.utc).isoformat()),
    )
    print(out_path)
    print(json.dumps({
        'sequence_id': sequence_id,
        'num_frames': num_frames,
        'valid_hand_frames': int(hand_valid_mask.sum()),
        'camera_z_scale': camera_z_scale,
    }, ensure_ascii=False))


if __name__ == '__main__':
    main()
