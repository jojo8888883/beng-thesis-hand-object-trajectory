#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml


DEFAULT_RAW_ROOT = Path('./_DATA/paper_repro/dexycb/raw')
DEFAULT_OUTPUT_ROOT = Path('./_DATA/paper_repro/dexycb/derived/foundationpose_scenes')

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


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description='Prepare one DexYCB sequence-view as an official FoundationPose scene directory')
    ap.add_argument('--raw_root', default=str(DEFAULT_RAW_ROOT))
    ap.add_argument('--output_root', default=str(DEFAULT_OUTPUT_ROOT))
    ap.add_argument('--sequence_name', required=True, help='DexYCB sequence, e.g. 20200709-subject-01/20200709_141754')
    ap.add_argument('--camera_serial', required=True)
    ap.add_argument('--overwrite', action='store_true')
    return ap.parse_args()


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open('r', encoding='utf-8') as fh:
        return yaml.load(fh, Loader=yaml.FullLoader)


def build_sequence_id(sequence_name: str, camera_serial: str) -> str:
    return f"{sequence_name.strip('/').replace('/', '__')}__{camera_serial}"


def intrinsics_matrix(raw_root: Path, camera_serial: str) -> np.ndarray:
    intr = load_yaml(raw_root / 'calibration' / 'intrinsics' / f'{camera_serial}_640x480.yml')['color']
    return np.array([
        [intr['fx'], 0.0, intr['ppx']],
        [0.0, intr['fy'], intr['ppy']],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)


def list_frame_ids(camera_dir: Path) -> list[int]:
    return sorted(
        int(path.stem.split('_')[-1])
        for path in camera_dir.glob('color_*.jpg')
        if path.is_file()
    )


def ensure_clean_dir(path: Path, overwrite: bool) -> None:
    if path.exists() and overwrite:
        for child in sorted(path.rglob('*'), reverse=True):
            if child.is_symlink() or child.is_file():
                child.unlink()
            elif child.is_dir():
                child.rmdir()
    path.mkdir(parents=True, exist_ok=True)


def write_rgb_png(src_jpg: Path, dst_png: Path) -> None:
    image = cv2.imread(str(src_jpg), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f'failed to read rgb image: {src_jpg}')
    ok = cv2.imwrite(str(dst_png), image)
    if not ok:
        raise RuntimeError(f'failed to write rgb png: {dst_png}')


def link_or_copy_depth(src_png: Path, dst_png: Path) -> None:
    if dst_png.exists() or dst_png.is_symlink():
        dst_png.unlink()
    try:
        dst_png.symlink_to(src_png)
    except Exception:
        image = cv2.imread(str(src_png), cv2.IMREAD_UNCHANGED)
        if image is None:
            raise RuntimeError(f'failed to read depth image: {src_png}')
        ok = cv2.imwrite(str(dst_png), image)
        if not ok:
            raise RuntimeError(f'failed to write depth png: {dst_png}')


MIN_INIT_MASK_PIXELS = 4


def find_first_visible_frame(camera_dir: Path, frame_ids: list[int], object_id: int) -> tuple[int, np.ndarray, int]:
    for idx, frame_id in enumerate(frame_ids):
        label = np.load(camera_dir / f'labels_{frame_id:06d}.npz')
        seg = np.asarray(label['seg'])
        mask = (seg == object_id).astype(np.uint8) * 255
        if int((mask > 0).sum()) >= MIN_INIT_MASK_PIXELS:
            return idx, frame_id, mask
    raise RuntimeError(
        f'object id {object_id} never reaches init-mask threshold '
        f'({MIN_INIT_MASK_PIXELS} px) in sequence-view: {camera_dir}'
    )


def main() -> None:
    args = parse_args()
    raw_root = Path(args.raw_root).resolve()
    output_root = Path(args.output_root).resolve()
    sequence_name = args.sequence_name.strip('/')
    camera_serial = args.camera_serial

    sequence_dir = raw_root / sequence_name
    camera_dir = sequence_dir / camera_serial
    meta_path = sequence_dir / 'meta.yml'
    if not meta_path.exists():
        raise FileNotFoundError(f'missing meta.yml: {meta_path}')
    if not camera_dir.exists():
        raise FileNotFoundError(f'missing camera dir: {camera_dir}')

    meta = load_yaml(meta_path)
    grasp_ind = int(meta['ycb_grasp_ind'])
    object_id = int(meta['ycb_ids'][grasp_ind])
    object_name = YCB_CLASSES[object_id]
    mesh_path = (raw_root / 'models' / object_name / 'textured_simple.obj').resolve()
    if not mesh_path.exists():
        raise FileNotFoundError(f'missing mesh path: {mesh_path}')

    full_frame_ids = list_frame_ids(camera_dir)
    if not full_frame_ids:
        raise RuntimeError(f'no rgb frames found under: {camera_dir}')

    first_visible_idx, first_visible_frame, first_mask = find_first_visible_frame(camera_dir, full_frame_ids, object_id)
    scene_frame_ids = full_frame_ids[first_visible_idx:]
    if not scene_frame_ids:
        raise RuntimeError(f'no scene frame_ids remain after first visible frame: {camera_dir}')

    sequence_id = build_sequence_id(sequence_name, camera_serial)
    out_dir = output_root / sequence_id
    rgb_dir = out_dir / 'rgb'
    depth_dir = out_dir / 'depth'
    mask_dir = out_dir / 'masks'
    for p in [rgb_dir, depth_dir, mask_dir]:
        ensure_clean_dir(p, overwrite=args.overwrite)

    # Export only the contiguous visible suffix so FoundationPose can register on its first scene frame.
    for frame_id in scene_frame_ids:
        src_rgb = camera_dir / f'color_{frame_id:06d}.jpg'
        src_depth = camera_dir / f'aligned_depth_to_color_{frame_id:06d}.png'
        dst_rgb = rgb_dir / f'{frame_id:06d}.png'
        dst_depth = depth_dir / f'{frame_id:06d}.png'
        if args.overwrite or not dst_rgb.exists():
            write_rgb_png(src_rgb, dst_rgb)
        if args.overwrite or not dst_depth.exists():
            link_or_copy_depth(src_depth, dst_depth)

    # Accepted project policy: use label-derived first visible-frame object mask only for initialization.
    first_mask_path = mask_dir / f'{first_visible_frame:06d}.png'
    ok = cv2.imwrite(str(first_mask_path), first_mask)
    if not ok:
        raise RuntimeError(f'failed to write first visible-frame mask: {first_mask_path}')

    np.savetxt(out_dir / 'cam_K.txt', intrinsics_matrix(raw_root, camera_serial), fmt='%.15e')
    (out_dir / 'cad.info').write_text(str(mesh_path), encoding='utf-8')

    manifest = {
        'source_dataset': 'DexYCB',
        'sequence_id': sequence_id,
        'sequence_name': sequence_name,
        'camera_serial': camera_serial,
        'object_id': object_id,
        'object_name': object_name,
        'mesh_path': str(mesh_path),
        'full_num_frames': len(full_frame_ids),
        'scene_num_frames': len(scene_frame_ids),
        'full_frame_ids': full_frame_ids,
        'scene_frame_ids': scene_frame_ids,
        'first_visible_frame_id': first_visible_frame,
        'scene_start_index': first_visible_idx,
        'rgb_dir': str(rgb_dir),
        'depth_dir': str(depth_dir),
        'mask_dir': str(mask_dir),
        'first_mask_source': 'dexycb_label_first_visible_frame_only',
        'notes': 'Only the first visible-frame object mask is label-derived for FoundationPose initialization; earlier frames with no visible object are excluded from the FoundationPose scene, while downstream export maps predictions back to the full sequence frame_ids.',
    }
    (out_dir / 'scene_manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding='utf-8')

    print(out_dir)
    print(json.dumps({
        'sequence_id': sequence_id,
        'full_num_frames': len(full_frame_ids),
        'scene_num_frames': len(scene_frame_ids),
        'first_visible_frame_id': first_visible_frame,
        'object_name': object_name,
        'mask_source': manifest['first_mask_source'],
    }, ensure_ascii=False))


if __name__ == '__main__':
    main()
