#!/usr/bin/env python3
"""
Export FoundationPose upstream outputs to extract_input_data.py contract:
<seq_dir>/foundationpose_output_mirror_fix/frame_xxxxxx_poses.npz

Contract keys per frame:
- pose         (recommended 4x4)
- center_pose  (recommended 4x4)
"""
import argparse
import json
import re
from pathlib import Path
import sys


def import_np():
    try:
        import numpy as np
        return np
    except Exception as e:
        print(f"[ERROR] numpy required: {e}")
        sys.exit(2)


def frame_idx_from_name(name: str):
    m = re.search(r'(\d+)', name)
    return int(m.group(1)) if m else None


def list_rgb_indices(seq_dir: Path):
    rgb = seq_dir / 'rgb'
    if not rgb.exists():
        return []
    out = []
    for p in sorted([x for x in rgb.iterdir() if x.is_file()]):
        idx = frame_idx_from_name(p.stem)
        if idx is not None:
            out.append((idx, p.name))
    return out


def load_pose_from_txt(txt_file: Path):
    np = import_np()
    try:
        arr = np.loadtxt(txt_file)
        arr = np.array(arr).reshape(4, 4)
        return arr
    except Exception:
        return None


def load_raw_item(raw_file: Path):
    np = import_np()
    if raw_file.suffix.lower() == '.npz':
        d = np.load(raw_file, allow_pickle=True)
        out = {
            'pose': d['pose'] if 'pose' in d.files else d['ob_in_cam'] if 'ob_in_cam' in d.files else None,
            'center_pose': d['center_pose'] if 'center_pose' in d.files else None,
        }
        return out

    if raw_file.suffix.lower() == '.json':
        j = json.loads(raw_file.read_text(encoding='utf-8'))
        return {
            'pose': j.get('pose', j.get('ob_in_cam')),
            'center_pose': j.get('center_pose'),
        }

    if raw_file.suffix.lower() == '.txt':
        p = load_pose_from_txt(raw_file)
        return {'pose': p, 'center_pose': None}

    return {'pose': None, 'center_pose': None}


def normalize_pose_item(item, center_strategy='copy_pose'):
    np = import_np()
    pose = item.get('pose')
    cp = item.get('center_pose')

    if pose is None:
        return None

    pose = np.array(pose)
    if pose.size != 16:
        return None
    pose = pose.reshape(4, 4)

    if cp is None:
        if center_strategy == 'copy_pose':
            cp = pose.copy()
        else:
            cp = np.eye(4, dtype=float)
    else:
        cp = np.array(cp)
        if cp.size != 16:
            cp = pose.copy() if center_strategy == 'copy_pose' else np.eye(4, dtype=float)
        else:
            cp = cp.reshape(4, 4)

    return {'pose': pose, 'center_pose': cp}


def main():
    ap = argparse.ArgumentParser(description='Export FoundationPose raw outputs to foundationpose_output_mirror_fix/*_poses.npz')
    ap.add_argument('--seq_dir', required=True)
    ap.add_argument('--raw_dir', default=None, help='Default: <seq_dir>/foundationpose_raw_output')
    ap.add_argument('--output_dir', default=None, help='Default: <seq_dir>/foundationpose_output_mirror_fix')
    ap.add_argument('--raw_glob', default='*.npz,*.json,*.txt', help='Comma-separated patterns in raw_dir')
    ap.add_argument('--txt_pose_dir', default=None, help='Optional explicit txt pose dir (e.g., <raw_dir>/ob_in_cam)')
    ap.add_argument('--center_strategy', choices=['copy_pose', 'identity'], default='copy_pose')
    ap.add_argument('--allow_placeholder', action='store_true', help='If raw missing, emit identity placeholders by rgb index')
    ap.add_argument('--inspect', action='store_true')
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()

    np = import_np()
    seq = Path(args.seq_dir).resolve()
    raw = Path(args.raw_dir).resolve() if args.raw_dir else (seq / 'foundationpose_raw_output')
    out = Path(args.output_dir).resolve() if args.output_dir else (seq / 'foundationpose_output_mirror_fix')

    if not seq.exists():
        print(f'[ERROR] seq_dir not found: {seq}')
        sys.exit(2)

    patterns = [x.strip() for x in args.raw_glob.split(',') if x.strip()]
    raw_files = []
    if raw.exists():
        for pat in patterns:
            raw_files.extend(sorted(raw.glob(pat)))

    # include txt poses from ob_in_cam if present
    txt_pose_dir = Path(args.txt_pose_dir).resolve() if args.txt_pose_dir else (raw / 'ob_in_cam')
    if txt_pose_dir.exists():
        raw_files.extend(sorted(txt_pose_dir.glob('*.txt')))

    raw_files = sorted(set(raw_files), key=lambda p: p.name)
    rgb_idx = list_rgb_indices(seq)

    if args.inspect:
        print(f'[inspect] seq={seq}')
        print(f'[inspect] raw_dir={raw} files={len(raw_files)} txt_pose_dir={txt_pose_dir}')
        for f in raw_files[:20]:
            if f.suffix.lower() == '.npz':
                try:
                    d = np.load(f, allow_pickle=True)
                    print(f'  - {f.name}: keys={list(d.files)}')
                except Exception as e:
                    print(f'  - {f.name}: read_error={e}')
            elif f.suffix.lower() == '.json':
                try:
                    j = json.loads(f.read_text(encoding='utf-8'))
                    print(f'  - {f.name}: keys={list(j.keys())}')
                except Exception as e:
                    print(f'  - {f.name}: read_error={e}')
            else:
                print(f'  - {f.name}: txt_pose_candidate')
        print(f'[inspect] rgb_indexed_frames={len(rgb_idx)}')

    by_idx = {}
    for f in raw_files:
        idx = frame_idx_from_name(f.stem)
        if idx is None:
            continue
        item = normalize_pose_item(load_raw_item(f), center_strategy=args.center_strategy)
        if item is not None:
            by_idx[idx] = item

    target_indices = [i for i, _ in rgb_idx] if rgb_idx else sorted(by_idx.keys())
    if not target_indices:
        print('[ERROR] no target frames found (no rgb frames and no parseable raw frame indices)')
        sys.exit(2)

    missing = [i for i in target_indices if i not in by_idx]
    if missing and not args.allow_placeholder:
        print(f'[ERROR] missing mapped frames: {len(missing)} (first={missing[:10]}). Use --allow_placeholder to emit placeholders.')
        sys.exit(2)

    print(f'[plan] seq={seq}')
    print(f'[plan] output_dir={out}')
    print(f'[plan] target_frames={len(target_indices)} mapped={len(by_idx)} missing={len(missing)}')

    if args.dry_run:
        print('[dry-run] no files written')
        return

    out.mkdir(parents=True, exist_ok=True)
    for idx in target_indices:
        item = by_idx.get(idx)
        if item is None:
            pose = np.eye(4, dtype=float)
            cp = pose.copy() if args.center_strategy == 'copy_pose' else np.eye(4, dtype=float)
            item = {'pose': pose, 'center_pose': cp}
        dst = out / f'frame_{idx:06d}_poses.npz'
        np.savez_compressed(dst, **item)

    print(f'[done] wrote {len(target_indices)} files to {out}')
    print('[mapping]')
    print('  pose        <- pose | ob_in_cam | ob_in_cam/*.txt(4x4)')
    print('  center_pose <- center_pose if present; else by center_strategy')
    print(f'[placeholder strategy] missing frame -> pose=I4, center_pose={"pose copy" if args.center_strategy=="copy_pose" else "I4"}')


if __name__ == '__main__':
    main()
