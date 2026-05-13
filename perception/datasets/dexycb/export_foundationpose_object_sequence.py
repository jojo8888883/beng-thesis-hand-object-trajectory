#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


DEFAULT_SCENE_ROOT = Path('./_DATA/paper_repro/dexycb/derived/foundationpose_scenes')
DEFAULT_OUTPUT_ROOT = Path('./_DATA/paper_repro/dexycb/derived/foundationpose_object_sequences')


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description='Export FoundationPose raw ob_in_cam results to a structured DexYCB object trajectory file')
    ap.add_argument('--scene_dir', required=True)
    ap.add_argument('--output_root', default=str(DEFAULT_OUTPUT_ROOT))
    ap.add_argument('--skip_existing', action='store_true')
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    scene_dir = Path(args.scene_dir).resolve()
    output_root = Path(args.output_root).resolve()
    manifest_path = scene_dir / 'scene_manifest.json'
    if not manifest_path.exists():
        raise FileNotFoundError(f'missing scene_manifest.json: {manifest_path}')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))

    raw_dir = scene_dir / 'foundationpose_raw_output' / 'ob_in_cam'
    if not raw_dir.exists():
        raise FileNotFoundError(f'missing raw pose dir: {raw_dir}')

    full_frame_ids = [int(x) for x in manifest['full_frame_ids']]
    scene_frame_ids = [int(x) for x in manifest['scene_frame_ids']]
    frame_to_index = {frame_id: idx for idx, frame_id in enumerate(full_frame_ids)}
    num_frames = len(full_frame_ids)
    cam_T_object = np.repeat(np.eye(4, dtype=np.float32)[None, :, :], num_frames, axis=0)
    object_valid_mask = np.zeros((num_frames,), dtype=bool)

    for frame_id in scene_frame_ids:
        pose_path = raw_dir / f'{frame_id:06d}.txt'
        if not pose_path.exists():
            continue
        pose = np.loadtxt(pose_path).reshape(4, 4).astype(np.float32)
        out_idx = frame_to_index[frame_id]
        cam_T_object[out_idx] = pose
        object_valid_mask[out_idx] = True

    sequence_id = str(manifest['sequence_id'])
    out_path = output_root / f'{sequence_id}.npz'
    if args.skip_existing and out_path.exists():
        print(out_path)
        print(json.dumps({'status': 'skipped_existing', 'valid_object_frames': int(object_valid_mask.sum())}, ensure_ascii=False))
        return

    output_root.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        sequence_id=np.array(sequence_id),
        sequence_name=np.array(manifest['sequence_name']),
        camera_serial=np.array(manifest['camera_serial']),
        object_id=np.array(int(manifest['object_id']), dtype=np.int32),
        object_name=np.array(manifest['object_name']),
        object_mesh_path=np.array(manifest['mesh_path']),
        frame_ids=np.array(full_frame_ids, dtype=np.int32),
        scene_frame_ids=np.array(scene_frame_ids, dtype=np.int32),
        num_frames=np.array(num_frames, dtype=np.int32),
        scene_num_frames=np.array(len(scene_frame_ids), dtype=np.int32),
        cam_T_object=cam_T_object,
        object_valid_mask=object_valid_mask,
        source_scene_dir=np.array(str(scene_dir)),
        source_raw_dir=np.array(str(raw_dir)),
        first_mask_source=np.array(manifest['first_mask_source']),
        first_visible_frame_id=np.array(int(manifest['first_visible_frame_id']), dtype=np.int32),
        generated_at_utc=np.array(datetime.now(timezone.utc).isoformat()),
    )
    print(out_path)
    print(json.dumps({
        'sequence_id': sequence_id,
        'num_frames': num_frames,
        'scene_num_frames': len(scene_frame_ids),
        'valid_object_frames': int(object_valid_mask.sum()),
    }, ensure_ascii=False))


if __name__ == '__main__':
    main()
