#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml


DEFAULT_RAW_ROOT = Path('./_DATA/paper_repro/dexycb/raw')
DEFAULT_OUTPUT_ROOT = Path('./_DATA/paper_repro/dexycb/derived/hamer_scenes')


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open('r', encoding='utf-8') as fh:
        return yaml.load(fh, Loader=yaml.FullLoader)


def build_sequence_id(sequence_name: str, camera_serial: str) -> str:
    safe = sequence_name.strip('/').replace('/', '__')
    return f'{safe}__{camera_serial}'


def find_frame_ids(camera_dir: Path) -> list[int]:
    return sorted(
        int(path.stem.split('_')[-1])
        for path in camera_dir.glob('color_*.jpg')
        if path.is_file()
    )


def ensure_symlink(src: Path, dst: Path) -> None:
    if dst.is_symlink() and dst.resolve() == src.resolve():
        return
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    dst.symlink_to(src)


def bbox_from_joint_2d(joint_2d: np.ndarray, image_width: int, image_height: int, bbox_scale: float) -> list[float] | None:
    valid = (joint_2d[:, 0] >= 0.0) & (joint_2d[:, 1] >= 0.0)
    if not np.any(valid):
        return None
    pts = joint_2d[valid].astype(np.float32)
    xy_min = pts.min(axis=0)
    xy_max = pts.max(axis=0)
    center = (xy_min + xy_max) / 2.0
    side = float(max(xy_max[0] - xy_min[0], xy_max[1] - xy_min[1], 1.0) * bbox_scale)
    half = side / 2.0
    x0 = max(0.0, center[0] - half)
    y0 = max(0.0, center[1] - half)
    x1 = min(float(image_width - 1), center[0] + half)
    y1 = min(float(image_height - 1), center[1] + half)
    if x1 <= x0 or y1 <= y0:
        return None
    return [float(x0), float(y0), float(x1), float(y1)]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description='Prepare a DexYCB single-view HaMeR hand scene using GT-derived bbox and hand side')
    ap.add_argument('--raw_root', default=str(DEFAULT_RAW_ROOT))
    ap.add_argument('--output_root', default=str(DEFAULT_OUTPUT_ROOT))
    ap.add_argument('--sequence_name', required=True, help='Example: 20200709-subject-01/20200709_141754')
    ap.add_argument('--camera_serial', required=True, help='Example: 836212060125')
    ap.add_argument('--bbox_scale', type=float, default=1.25)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    raw_root = Path(args.raw_root).resolve()
    output_root = Path(args.output_root).resolve()
    sequence_name = args.sequence_name.strip('/')
    camera_serial = args.camera_serial

    sequence_dir = raw_root / sequence_name
    camera_dir = sequence_dir / camera_serial
    meta_path = sequence_dir / 'meta.yml'
    intrinsics_path = raw_root / 'calibration' / 'intrinsics' / f'{camera_serial}_640x480.yml'

    if not sequence_dir.exists():
        raise FileNotFoundError(f'missing sequence dir: {sequence_dir}')
    if not camera_dir.exists():
        raise FileNotFoundError(f'missing camera dir: {camera_dir}')
    if not meta_path.exists():
        raise FileNotFoundError(f'missing meta.yml: {meta_path}')
    if not intrinsics_path.exists():
        raise FileNotFoundError(f'missing intrinsics: {intrinsics_path}')

    meta = load_yaml(meta_path)
    intrinsics = load_yaml(intrinsics_path).get('color', {})
    image_width = int(intrinsics.get('width', 640))
    image_height = int(intrinsics.get('height', 480))
    hand_side = str(meta['mano_sides'][0]).lower()

    sequence_id = build_sequence_id(sequence_name, camera_serial)
    scene_dir = output_root / sequence_id
    rgb_dir = scene_dir / 'rgb'
    rgb_dir.mkdir(parents=True, exist_ok=True)

    frame_ids = find_frame_ids(camera_dir)
    bbox_map: dict[str, list[float]] = {}
    side_map: dict[str, str] = {}

    for frame_id in frame_ids:
        src_rgb = camera_dir / f'color_{frame_id:06d}.jpg'
        if not src_rgb.exists():
            raise FileNotFoundError(f'missing color frame: {src_rgb}')
        dst_rgb = rgb_dir / f'frame_{frame_id:06d}.jpg'
        ensure_symlink(src_rgb, dst_rgb)

        label_path = camera_dir / f'labels_{frame_id:06d}.npz'
        if not label_path.exists():
            raise FileNotFoundError(f'missing label file: {label_path}')
        label = np.load(label_path)
        joint_2d = np.asarray(label['joint_2d'], dtype=np.float32).reshape(-1, 21, 2)[0]
        bbox = bbox_from_joint_2d(joint_2d, image_width=image_width, image_height=image_height, bbox_scale=args.bbox_scale)
        if bbox is None:
            continue
        bbox_map[dst_rgb.name] = bbox
        side_map[dst_rgb.name] = hand_side

    if not frame_ids:
        raise RuntimeError(f'no rgb frames found under: {camera_dir}')

    (scene_dir / 'bbox.json').write_text(json.dumps(bbox_map, indent=2, ensure_ascii=False), encoding='utf-8')
    (scene_dir / 'side.json').write_text(json.dumps(side_map, indent=2, ensure_ascii=False), encoding='utf-8')

    manifest = {
        'sequence_id': sequence_id,
        'sequence_name': sequence_name,
        'camera_serial': camera_serial,
        'frame_ids': frame_ids,
        'num_frames': len(frame_ids),
        'image_width': image_width,
        'image_height': image_height,
        'hand_side': hand_side,
        'rgb_dir': str(rgb_dir),
        'bbox_file': 'bbox.json',
        'side_file': 'side.json',
        'bbox_source': 'DexYCB label joint_2d with square scale',
        'side_source': 'DexYCB meta mano_sides[0]',
        'valid_bbox_frames': len(bbox_map),
        'bbox_scale': float(args.bbox_scale),
    }
    (scene_dir / 'scene_manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding='utf-8')
    print(scene_dir)
    print(json.dumps({'sequence_id': sequence_id, 'num_frames': len(frame_ids), 'valid_bbox_frames': len(bbox_map)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
