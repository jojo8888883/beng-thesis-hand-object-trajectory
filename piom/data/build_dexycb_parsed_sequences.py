#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from piom.data.hand_semantics_utils import HAND_SEMANTICS_CHOICES, resolve_hand_targets


DEFAULT_PACKAGE_ROOT = Path('./_DATA/paper_repro/dexycb/derived/perception_packages_parsed')
DEFAULT_OUTPUT_ROOT = Path('./_DATA/paper_repro/dexycb/derived/piom_training_data/parsed_sequences')


def get_np():
    import numpy as np
    return np


def list_packages(package_root: Path) -> list[Path]:
    return sorted([p for p in package_root.iterdir() if p.is_dir()])


def load_package(package_dir: Path) -> tuple[dict, object, object, object, object]:
    np = get_np()
    manifest = json.loads((package_dir / 'manifest.json').read_text(encoding='utf-8'))
    camera = np.load(package_dir / 'camera.npz', allow_pickle=True)
    hand = np.load(package_dir / 'hand.npz', allow_pickle=True)
    obj = np.load(package_dir / 'object.npz', allow_pickle=True)
    points = np.load(package_dir / 'points.npz', allow_pickle=True)
    return manifest, camera, hand, obj, points


def export_parsed_sequence(package_dir: Path, output_root: Path, hand_semantics: str) -> dict[str, object]:
    np = get_np()
    manifest, camera, hand, obj, points = load_package(package_dir)
    sequence_id = str(manifest['sequence_id'])
    out_path = output_root / f'{sequence_id}.npz'
    hand_joints_3d = hand['hand_joints_3d']
    hand_pcd = points['hand_pcd']
    if hand_semantics == 'mano_reconstructed':
        hand_joints_3d, hand_pcd = resolve_hand_targets(
            cam_T_wrist=hand['cam_T_wrist'],
            mano_pose=hand['mano_pose'],
            mano_shape=hand['mano_shape'],
            hand_joints_3d=hand_joints_3d,
            hand_pcd=hand_pcd,
            hand_valid_mask=hand['hand_valid_mask'],
        )

    payload = {
        'sequence_id': np.array(sequence_id),
        'source_package_dir': np.array(str(package_dir)),
        'source_dataset': np.array(manifest.get('source_dataset', 'DexYCB')),
        'source_variant': np.array(manifest.get('source_variant', 'parsed_side')),
        'hand_semantics': np.array(hand_semantics),
        'sequence_name': np.array(manifest['sequence_name']),
        'camera_serial': np.array(manifest['camera_serial']),
        'object_name': np.array(manifest['object_name']),
        'object_mesh_path': np.array(manifest['object_mesh_path']),
        'num_frames': np.array(int(manifest['num_frames']), dtype=np.int32),
        'frame_ids': camera['frame_ids'],
        'K': camera['K'],
        'cam_T_wrist': hand['cam_T_wrist'],
        'mano_pose': hand['mano_pose'],
        'mano_shape': hand['mano_shape'],
        'hand_joints_3d': hand_joints_3d,
        'hand_valid_mask': hand['hand_valid_mask'],
        'hand_pcd': hand_pcd,
        'cam_T_object': obj['cam_T_object'],
        'object_valid_mask': obj['object_valid_mask'],
        'object_pcd': points['object_pcd'],
        'depth_valid_mask': points['depth_valid_mask'],
    }
    if 'object_id' in obj.files:
        payload['object_id'] = obj['object_id']

    np.savez_compressed(out_path, **payload)
    return {
        'sequence_id': sequence_id,
        'sequence_name': manifest['sequence_name'],
        'camera_serial': manifest['camera_serial'],
        'object_name': manifest['object_name'],
        'num_frames': int(manifest['num_frames']),
        'source_package_dir': str(package_dir),
        'parsed_sequence_file': str(out_path),
        'hand_semantics': hand_semantics,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description='Build DexYCB parsed-side sequence files for PIOM fine-tune data construction')
    ap.add_argument('--package_root', default=str(DEFAULT_PACKAGE_ROOT))
    ap.add_argument('--output_root', default=str(DEFAULT_OUTPUT_ROOT))
    ap.add_argument('--limit', type=int, default=0, help='0 means no limit')
    ap.add_argument('--skip_existing', action='store_true')
    ap.add_argument('--hand_semantics', default='stored', choices=HAND_SEMANTICS_CHOICES)
    args = ap.parse_args()

    package_root = Path(args.package_root).resolve()
    output_root = Path(args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    packages = list_packages(package_root)
    if args.limit > 0:
        packages = packages[: args.limit]
    if not packages:
        raise RuntimeError(f'no parsed package dirs under: {package_root}')

    items: list[dict[str, object]] = []
    built = 0
    skipped = 0
    for package_dir in packages:
        out_path = output_root / f'{package_dir.name}.npz'
        if args.skip_existing and out_path.exists():
            skipped += 1
            items.append({
                'sequence_id': package_dir.name,
                'parsed_sequence_file': str(out_path),
                'status': 'skipped_existing',
                'hand_semantics': args.hand_semantics,
            })
            continue

        item = export_parsed_sequence(package_dir, output_root, hand_semantics=args.hand_semantics)
        item['status'] = 'built'
        items.append(item)
        built += 1

    index = {
        'generated_at_utc': datetime.now(timezone.utc).isoformat(),
        'package_root': str(package_root),
        'output_root': str(output_root),
        'hand_semantics': args.hand_semantics,
        'built_count': built,
        'skipped_count': skipped,
        'items': items,
    }
    index_path = output_root / 'index.json'
    index_path.write_text(json.dumps(index, indent=2, ensure_ascii=False), encoding='utf-8')
    print(index_path)
    print(json.dumps({'built_count': built, 'skipped_count': skipped}, ensure_ascii=False))


if __name__ == '__main__':
    main()
