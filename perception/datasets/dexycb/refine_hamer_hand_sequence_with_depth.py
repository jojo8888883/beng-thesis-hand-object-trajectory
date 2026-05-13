#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree


DEFAULT_INPUT_ROOT = Path('./_DATA/paper_repro/dexycb/derived/hamer_hand_sequences')
DEFAULT_OUTPUT_ROOT = Path('./_DATA/paper_repro/dexycb/derived/hamer_hand_sequences_refined')
DEFAULT_RAW_ROOT = Path('./_DATA/paper_repro/dexycb/raw')
HAND_SEG_LABEL = 255
MAX_DEPTH_METERS = 3.0
MAX_OBS_POINTS = 2048
ICP_ITERS = 8
CORR_THRESHOLD_METERS = 0.02
MIN_CORRESPONDENCES = 64
MAX_ROTATION_DEG = 45.0
MAX_TRANSLATION_METERS = 0.05


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description='Refine a structured DexYCB HaMeR hand trajectory with raw depth + hand segmentation via rigid ICP'
    )
    ap.add_argument('--sequence_id', required=True)
    ap.add_argument('--input_root', default=str(DEFAULT_INPUT_ROOT))
    ap.add_argument('--output_root', default=str(DEFAULT_OUTPUT_ROOT))
    ap.add_argument('--raw_root', default=str(DEFAULT_RAW_ROOT))
    ap.add_argument('--skip_existing', action='store_true')
    return ap.parse_args()


def axis_angle_to_rotmat(rotvec: np.ndarray) -> np.ndarray:
    rotmat, _ = cv2.Rodrigues(np.asarray(rotvec, dtype=np.float64).reshape(3, 1))
    return rotmat.astype(np.float32)


def rotmat_to_axis_angle(rotmat: np.ndarray) -> np.ndarray:
    rotvec, _ = cv2.Rodrigues(np.asarray(rotmat, dtype=np.float64))
    return rotvec.reshape(3).astype(np.float32)


def rotation_angle_deg(rotmat: np.ndarray) -> float:
    trace = float(np.trace(rotmat))
    cos_theta = np.clip((trace - 1.0) / 2.0, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_theta)))


def best_fit_transform(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    src_center = source.mean(axis=0)
    tgt_center = target.mean(axis=0)
    H = (source - src_center).T @ (target - tgt_center)
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0.0:
        Vt[-1, :] *= -1.0
        R = Vt.T @ U.T
    t = tgt_center - R @ src_center
    return R.astype(np.float32), t.astype(np.float32)


def sample_points(points: np.ndarray, max_points: int, rng: np.random.Generator) -> np.ndarray:
    if points.shape[0] <= max_points:
        return points.astype(np.float32)
    idx = rng.choice(points.shape[0], size=max_points, replace=False)
    return points[idx].astype(np.float32)


def backproject_depth_points(depth_m: np.ndarray, mask: np.ndarray, K: np.ndarray) -> np.ndarray:
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return np.zeros((0, 3), dtype=np.float32)
    z = depth_m[ys, xs].astype(np.float32)
    fx = float(K[0, 0])
    fy = float(K[1, 1])
    cx = float(K[0, 2])
    cy = float(K[1, 2])
    x = (xs.astype(np.float32) - cx) * z / fx
    y = (ys.astype(np.float32) - cy) * z / fy
    return np.stack([x, y, z], axis=1).astype(np.float32)


def masked_nn_error(source: np.ndarray, target: np.ndarray, threshold: float) -> tuple[float, np.ndarray, np.ndarray]:
    tree = cKDTree(target)
    dists, idx = tree.query(source, k=1)
    valid = np.isfinite(dists) & (dists < threshold)
    if not np.any(valid):
        return float('inf'), valid, idx
    return float(np.mean(dists[valid])), valid, idx


def run_rigid_icp(source: np.ndarray, target: np.ndarray) -> dict[str, object]:
    source = source.astype(np.float32)
    target = target.astype(np.float32)
    pre_error, _, _ = masked_nn_error(source, target, CORR_THRESHOLD_METERS)
    transformed = source.copy()
    total_R = np.eye(3, dtype=np.float32)
    total_t = np.zeros((3,), dtype=np.float32)

    for _ in range(ICP_ITERS):
        _, valid, idx = masked_nn_error(transformed, target, CORR_THRESHOLD_METERS)
        if int(valid.sum()) < MIN_CORRESPONDENCES:
            break
        matched_src = transformed[valid]
        matched_tgt = target[idx[valid]]
        delta_R, delta_t = best_fit_transform(matched_src, matched_tgt)
        transformed = (transformed @ delta_R.T + delta_t[None, :]).astype(np.float32)
        total_R = (delta_R @ total_R).astype(np.float32)
        total_t = (delta_R @ total_t + delta_t).astype(np.float32)
        if np.linalg.norm(delta_t) < 1e-5 and rotation_angle_deg(delta_R) < 0.05:
            break

    post_error, post_valid, _ = masked_nn_error(transformed, target, CORR_THRESHOLD_METERS)
    rot_deg = rotation_angle_deg(total_R)
    trans_norm = float(np.linalg.norm(total_t))
    applied = (
        int(post_valid.sum()) >= MIN_CORRESPONDENCES
        and np.isfinite(pre_error)
        and np.isfinite(post_error)
        and post_error < pre_error
        and rot_deg <= MAX_ROTATION_DEG
        and trans_norm <= MAX_TRANSLATION_METERS
    )
    return {
        'refined_source': transformed,
        'R': total_R,
        't': total_t,
        'pre_error': pre_error,
        'post_error': post_error,
        'match_count': int(post_valid.sum()),
        'rotation_deg': rot_deg,
        'translation_norm': trans_norm,
        'applied': bool(applied),
    }


def load_depth_and_mask(raw_root: Path, sequence_name: str, camera_serial: str, frame_id: int) -> tuple[np.ndarray, np.ndarray]:
    camera_dir = raw_root / sequence_name / camera_serial
    depth_path = camera_dir / f'aligned_depth_to_color_{frame_id:06d}.png'
    label_path = camera_dir / f'labels_{frame_id:06d}.npz'
    if not depth_path.exists():
        raise FileNotFoundError(f'missing depth frame: {depth_path}')
    if not label_path.exists():
        raise FileNotFoundError(f'missing label file: {label_path}')
    depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
    if depth is None:
        raise RuntimeError(f'failed to read depth image: {depth_path}')
    depth_m = depth.astype(np.float32) / 1000.0
    label = np.load(label_path)
    seg = np.asarray(label['seg'])
    hand_mask = (seg == HAND_SEG_LABEL) & (depth_m > 0.0) & (depth_m < MAX_DEPTH_METERS)
    return depth_m, hand_mask


def main() -> None:
    args = parse_args()
    input_root = Path(args.input_root).resolve()
    output_root = Path(args.output_root).resolve()
    raw_root = Path(args.raw_root).resolve()
    input_path = input_root / f'{args.sequence_id}.npz'
    output_path = output_root / f'{args.sequence_id}.npz'

    if not input_path.exists():
        raise FileNotFoundError(f'missing hand sequence: {input_path}')
    if args.skip_existing and output_path.exists():
        print(output_path)
        print(json.dumps({'status': 'skipped_existing'}, ensure_ascii=False))
        return

    hand = np.load(input_path, allow_pickle=True)
    payload = {key: hand[key] for key in hand.files}
    frame_ids = np.asarray(hand['frame_ids'], dtype=np.int32)
    hand_valid_mask = np.asarray(hand['hand_valid_mask'], dtype=bool).copy()
    camera_K = np.asarray(hand['camera_K'], dtype=np.float32)
    sequence_name = str(np.asarray(hand['sequence_name']).item())
    camera_serial = str(np.asarray(hand['camera_serial']).item())

    cam_T_wrist = np.asarray(hand['cam_T_wrist'], dtype=np.float32).copy()
    mano_pose = np.asarray(hand['mano_pose'], dtype=np.float32).copy()
    hand_joints_3d = np.asarray(hand['hand_joints_3d'], dtype=np.float32).copy()
    hand_pcd = np.asarray(hand['hand_pcd'], dtype=np.float32).copy()

    refine_attempted_mask = np.zeros_like(hand_valid_mask, dtype=bool)
    refine_applied_mask = np.zeros_like(hand_valid_mask, dtype=bool)
    refine_match_count = np.zeros(frame_ids.shape[0], dtype=np.int32)
    refine_pre_mean_nn = np.full(frame_ids.shape[0], np.nan, dtype=np.float32)
    refine_post_mean_nn = np.full(frame_ids.shape[0], np.nan, dtype=np.float32)
    refine_rotation_deg = np.full(frame_ids.shape[0], np.nan, dtype=np.float32)
    refine_translation_norm = np.full(frame_ids.shape[0], np.nan, dtype=np.float32)

    for i, frame_id in enumerate(frame_ids):
        if not hand_valid_mask[i]:
            continue
        try:
            depth_m, hand_mask = load_depth_and_mask(raw_root, sequence_name, camera_serial, int(frame_id))
        except FileNotFoundError:
            continue
        if int(hand_mask.sum()) < MIN_CORRESPONDENCES:
            continue

        refine_attempted_mask[i] = True
        rng = np.random.default_rng(int(frame_id))
        observed_points = backproject_depth_points(depth_m, hand_mask, camera_K)
        observed_points = sample_points(observed_points, MAX_OBS_POINTS, rng)
        result = run_rigid_icp(hand_pcd[i], observed_points)

        refine_match_count[i] = int(result['match_count'])
        refine_pre_mean_nn[i] = np.float32(result['pre_error'])
        refine_post_mean_nn[i] = np.float32(result['post_error'])
        refine_rotation_deg[i] = np.float32(result['rotation_deg'])
        refine_translation_norm[i] = np.float32(result['translation_norm'])

        if not bool(result['applied']):
            continue

        delta_R = np.asarray(result['R'], dtype=np.float32)
        delta_t = np.asarray(result['t'], dtype=np.float32)
        old_rot = axis_angle_to_rotmat(mano_pose[i, :3])
        old_metric_t = cam_T_wrist[i, :3, 3] * 1000.0
        new_rot = (delta_R @ old_rot).astype(np.float32)
        new_metric_t = (delta_R @ old_metric_t + delta_t).astype(np.float32)

        cam_T_wrist[i, :3, :3] = new_rot
        cam_T_wrist[i, :3, 3] = new_metric_t / 1000.0
        mano_pose[i, :3] = rotmat_to_axis_angle(new_rot)
        hand_joints_3d[i] = (hand_joints_3d[i] @ delta_R.T + delta_t[None, :]).astype(np.float32)
        hand_pcd[i] = np.asarray(result['refined_source'], dtype=np.float32)
        refine_applied_mask[i] = True

    payload.update({
        'cam_T_wrist': cam_T_wrist,
        'mano_pose': mano_pose,
        'hand_joints_3d': hand_joints_3d,
        'hand_pcd': hand_pcd,
        'depth_refine_attempted_mask': refine_attempted_mask,
        'depth_refine_applied_mask': refine_applied_mask,
        'depth_refine_match_count': refine_match_count,
        'depth_refine_pre_mean_nn': refine_pre_mean_nn,
        'depth_refine_post_mean_nn': refine_post_mean_nn,
        'depth_refine_rotation_deg': refine_rotation_deg,
        'depth_refine_translation_norm': refine_translation_norm,
        'depth_refine_method': np.array('dexycb_depth_seg_rigid_icp'),
        'source_hand_sequence_path': np.array(str(input_path)),
        'generated_at_utc': np.array(datetime.now(timezone.utc).isoformat()),
    })

    output_root.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, **payload)

    attempted = int(refine_attempted_mask.sum())
    applied = int(refine_applied_mask.sum())
    summary = {
        'sequence_id': args.sequence_id,
        'attempted_frames': attempted,
        'applied_frames': applied,
        'valid_hand_frames': int(hand_valid_mask.sum()),
    }
    if applied:
        summary['mean_pre_nn'] = float(np.nanmean(refine_pre_mean_nn[refine_applied_mask]))
        summary['mean_post_nn'] = float(np.nanmean(refine_post_mean_nn[refine_applied_mask]))
    print(output_path)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == '__main__':
    main()
