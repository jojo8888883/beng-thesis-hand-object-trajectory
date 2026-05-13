#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


DEFAULT_GT_PACKAGE_ROOT = Path('./_DATA/paper_repro/derived/perception_packages/dexycb')
DEFAULT_HAND_SEQUENCE_ROOT = Path('./_DATA/paper_repro/dexycb/derived/hamer_hand_sequences_refined')
DEFAULT_OBJECT_SEQUENCE_ROOT = Path('./_DATA/paper_repro/dexycb/derived/foundationpose_object_sequences')
DEFAULT_OUTPUT_ROOT = Path('./_DATA/paper_repro/dexycb/derived/perception_packages_parsed')


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description='Merge DexYCB parsed-side hand/object trajectories into one PIOM-ready perception package')
    ap.add_argument('--sequence_id', required=True)
    ap.add_argument('--gt_package_root', default=str(DEFAULT_GT_PACKAGE_ROOT))
    ap.add_argument('--hand_sequence_root', default=str(DEFAULT_HAND_SEQUENCE_ROOT))
    ap.add_argument('--object_sequence_root', default=str(DEFAULT_OBJECT_SEQUENCE_ROOT))
    ap.add_argument('--output_root', default=str(DEFAULT_OUTPUT_ROOT))
    ap.add_argument('--skip_existing', action='store_true')
    return ap.parse_args()


def load_vertices_from_obj(mesh_path: Path) -> np.ndarray:
    verts = []
    with mesh_path.open('r', encoding='utf-8') as fh:
        for line in fh:
            if not line.startswith('v '):
                continue
            parts = line.strip().split()
            if len(parts) < 4:
                continue
            verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
    if not verts:
        raise RuntimeError(f'no vertices parsed from mesh: {mesh_path}')
    return np.asarray(verts, dtype=np.float32)


def main() -> None:
    args = parse_args()
    sequence_id = args.sequence_id
    gt_package_dir = Path(args.gt_package_root).resolve() / sequence_id
    hand_path = Path(args.hand_sequence_root).resolve() / f'{sequence_id}.npz'
    object_path = Path(args.object_sequence_root).resolve() / f'{sequence_id}.npz'
    output_dir = Path(args.output_root).resolve() / sequence_id

    if not gt_package_dir.exists():
        raise FileNotFoundError(f'missing gt package dir: {gt_package_dir}')
    if not hand_path.exists():
        raise FileNotFoundError(f'missing hand sequence: {hand_path}')
    if not object_path.exists():
        raise FileNotFoundError(f'missing object sequence: {object_path}')
    if args.skip_existing and (output_dir / 'manifest.json').exists():
        print(output_dir)
        print(json.dumps({'status': 'skipped_existing'}, ensure_ascii=False))
        return

    manifest = json.loads((gt_package_dir / 'manifest.json').read_text(encoding='utf-8'))
    camera = np.load(gt_package_dir / 'camera.npz', allow_pickle=True)
    gt_points = np.load(gt_package_dir / 'points.npz', allow_pickle=True)
    hand = np.load(hand_path, allow_pickle=True)
    obj = np.load(object_path, allow_pickle=True)

    frame_ids = np.asarray(camera['frame_ids'], dtype=np.int32)
    num_frames = int(frame_ids.shape[0])
    hand_frame_ids = np.asarray(hand['frame_ids'], dtype=np.int32)
    object_frame_ids = np.asarray(obj['frame_ids'], dtype=np.int32)
    if not np.array_equal(frame_ids, hand_frame_ids):
        raise ValueError('hand frame_ids do not match gt package camera frame_ids')
    if not np.array_equal(frame_ids, object_frame_ids):
        raise ValueError('object frame_ids do not match gt package camera frame_ids')

    mesh_path = Path(str(manifest['object_mesh_path'])).resolve()
    object_vertices = load_vertices_from_obj(mesh_path)
    cam_T_object = np.asarray(obj['cam_T_object'], dtype=np.float32)
    object_valid_mask = np.asarray(obj['object_valid_mask'], dtype=bool)
    object_pcd = np.zeros((num_frames, object_vertices.shape[0], 3), dtype=np.float32)
    for i in range(num_frames):
        if not object_valid_mask[i]:
            continue
        R = cam_T_object[i, :3, :3]
        t = cam_T_object[i, :3, 3]
        object_pcd[i] = (object_vertices @ R.T + t[None, :]).astype(np.float32)

    parsed_manifest = dict(manifest)
    parsed_manifest.update({
        'source_line': 'dexycb',
        'sequence_id': sequence_id,
        'source_variant': 'parsed_side',
        'camera_file': 'camera.npz',
        'hand_file': 'hand.npz',
        'object_file': 'object.npz',
        'points_file': 'points.npz',
        'has_gt': True,
        'has_dense_depth': True,
        'source_gt_package_dir': str(gt_package_dir),
        'source_hand_sequence': str(hand_path),
        'source_object_sequence': str(object_path),
    })
    if 'depth_refine_applied_mask' in hand.files:
        parsed_manifest['source_hand_sequence_refined'] = True
        parsed_manifest['refined_hand_frames'] = int(np.asarray(hand['depth_refine_applied_mask'], dtype=bool).sum())
        parsed_manifest['hand_refine_method'] = str(np.asarray(hand['depth_refine_method']).item())
    else:
        parsed_manifest['source_hand_sequence_refined'] = False
        parsed_manifest['refined_hand_frames'] = 0

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / 'manifest.json').write_text(json.dumps(parsed_manifest, indent=2, ensure_ascii=False), encoding='utf-8')

    np.savez_compressed(
        output_dir / 'camera.npz',
        K=np.asarray(camera['K']),
        frame_ids=frame_ids,
        image_size=np.asarray(camera['image_size']),
    )
    np.savez_compressed(
        output_dir / 'hand.npz',
        cam_T_wrist=np.asarray(hand['cam_T_wrist'], dtype=np.float32),
        mano_pose=np.asarray(hand['mano_pose'], dtype=np.float32),
        mano_shape=np.asarray(hand['mano_shape'], dtype=np.float32),
        hand_joints_3d=np.asarray(hand['hand_joints_3d'], dtype=np.float32),
        hand_valid_mask=np.asarray(hand['hand_valid_mask'], dtype=bool),
        mano_side=np.asarray(hand['mano_side']),
    )
    np.savez_compressed(
        output_dir / 'object.npz',
        cam_T_object=cam_T_object,
        object_valid_mask=object_valid_mask,
        object_name=np.asarray(obj['object_name']),
        object_id=np.asarray(obj['object_id'], dtype=np.int32),
    )
    np.savez_compressed(
        output_dir / 'points.npz',
        hand_pcd=np.asarray(hand['hand_pcd'], dtype=np.float32),
        object_pcd=object_pcd,
        depth_valid_mask=np.asarray(gt_points['depth_valid_mask'], dtype=bool),
    )

    print(output_dir)
    print(json.dumps({
        'sequence_id': sequence_id,
        'num_frames': num_frames,
        'valid_hand_frames': int(np.asarray(hand['hand_valid_mask'], dtype=bool).sum()),
        'valid_object_frames': int(object_valid_mask.sum()),
    }, ensure_ascii=False))


if __name__ == '__main__':
    main()
