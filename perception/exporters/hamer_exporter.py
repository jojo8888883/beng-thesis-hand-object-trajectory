#!/usr/bin/env python3
"""
Export HaMeR upstream outputs to extract_input_data.py contract:
<seq_dir>/hamer_output/frame_xxxxxx_mano_params.npz

Contract keys per frame:
- input_hand_rot      (recommended shape (1,3), rotvec axis-angle)
- input_hand_pca      (recommended shape (1,45))
- input_hand_transl   (recommended shape (3,))
- is_mirror           (bool/int)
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


def load_raw_item(raw_file: Path):
    """Return dict with canonical keys: rot(3,), pca(45,), transl(3,), is_mirror."""
    np = import_np()
    if raw_file.suffix.lower() == '.npz':
        d = np.load(raw_file, allow_pickle=True)
        # Preferred keys
        key_map = {
            'rot': ['input_hand_rot', 'pred_mano_global_orient', 'mano_global_orient', 'hand_rot'],
            'pca': ['input_hand_pca', 'pred_mano_pca', 'pred_mano_hand_pose_pca', 'mano_hand_pose_pca', 'hand_pca'],
            'transl': ['input_hand_transl', 'pred_mano_transl', 'mano_transl', 'hand_transl'],
            'is_mirror': ['is_mirror', 'mirror', 'is_right_mirror'],
        }
        out = {}
        for ckey, cands in key_map.items():
            for k in cands:
                if k in d.files:
                    out[ckey] = d[k]
                    break
        return out

    if raw_file.suffix.lower() == '.json':
        j = json.loads(raw_file.read_text(encoding='utf-8'))
        out = {
            'rot': j.get('input_hand_rot', j.get('pred_mano_global_orient', j.get('mano_global_orient', j.get('hand_rot')))),
            'pca': j.get('input_hand_pca', j.get('pred_mano_hand_pose_pca', j.get('pred_mano_pca', j.get('hand_pca')))),
            'transl': j.get('input_hand_transl', j.get('pred_mano_transl', j.get('mano_transl', j.get('hand_transl')))),
            'is_mirror': j.get('is_mirror', j.get('mirror', False)),
        }
        return out

    return {}


def normalize_item(item):
    np = import_np()
    # If any required piece missing, return invalid marker
    if item.get('rot') is None or item.get('pca') is None or item.get('transl') is None:
        return None

    rot = np.array(item['rot'])
    pca = np.array(item['pca'])
    transl = np.array(item['transl'])

    # Normalize shapes to contract recommendation
    rot = rot.reshape(-1)[:3]
    pca = pca.reshape(-1)[:45]
    transl = transl.reshape(-1)[:3]

    if rot.shape[0] != 3 or pca.shape[0] != 45 or transl.shape[0] != 3:
        return None

    return {
        'input_hand_rot': rot.reshape(1, 3),
        'input_hand_pca': pca.reshape(1, 45),
        'input_hand_transl': transl.reshape(3,),
        'is_mirror': bool(item.get('is_mirror', False)),
    }


def make_invalid_frame():
    np = import_np()
    return {
        'input_hand_rot': np.array([None], dtype=object),
        'input_hand_pca': np.zeros((1, 45), dtype=float),
        'input_hand_transl': np.zeros((3,), dtype=float),
        'is_mirror': False,
    }


def main():
    ap = argparse.ArgumentParser(description='Export HaMeR raw outputs to hamer_output/*_mano_params.npz')
    ap.add_argument('--seq_dir', required=True)
    ap.add_argument('--raw_dir', default=None, help='Default: <seq_dir>/hamer_raw_output')
    ap.add_argument('--output_dir', default=None, help='Default: <seq_dir>/hamer_output')
    ap.add_argument('--raw_glob', default='*.npz,*.json', help='Comma-separated patterns in raw_dir')
    ap.add_argument('--allow_placeholder', action='store_true', help='If raw missing, emit invalid placeholder frames by rgb index')
    ap.add_argument('--inspect', action='store_true', help='Print discovered raw keys/stats')
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()

    np = import_np()
    seq = Path(args.seq_dir).resolve()
    raw = Path(args.raw_dir).resolve() if args.raw_dir else (seq / 'hamer_raw_output')
    out = Path(args.output_dir).resolve() if args.output_dir else (seq / 'hamer_output')

    if not seq.exists():
        print(f'[ERROR] seq_dir not found: {seq}')
        sys.exit(2)

    patterns = [x.strip() for x in args.raw_glob.split(',') if x.strip()]
    raw_files = []
    if raw.exists():
        for pat in patterns:
            raw_files.extend(sorted(raw.glob(pat)))
    raw_files = sorted(set(raw_files), key=lambda p: p.name)

    rgb_idx = list_rgb_indices(seq)

    if args.inspect:
        print(f'[inspect] seq={seq}')
        print(f'[inspect] raw_dir={raw} files={len(raw_files)}')
        for f in raw_files[:20]:
            try:
                if f.suffix.lower() == '.npz':
                    d = np.load(f, allow_pickle=True)
                    print(f'  - {f.name}: keys={list(d.files)}')
                elif f.suffix.lower() == '.json':
                    j = json.loads(f.read_text(encoding='utf-8'))
                    print(f'  - {f.name}: keys={list(j.keys())}')
            except Exception as e:
                print(f'  - {f.name}: read_error={e}')
        print(f'[inspect] rgb_indexed_frames={len(rgb_idx)}')

    # Build mapping from frame idx -> canonical item
    by_idx = {}
    for f in raw_files:
        idx = frame_idx_from_name(f.stem)
        if idx is None:
            continue
        item = normalize_item(load_raw_item(f))
        if item is not None:
            by_idx[idx] = item

    target_indices = [i for i, _ in rgb_idx] if rgb_idx else sorted(by_idx.keys())
    if not target_indices:
        print('[ERROR] no target frames found (no rgb frames and no parseable raw frame indices)')
        sys.exit(2)

    # If missing and not allow_placeholder -> fail
    missing = [i for i in target_indices if i not in by_idx]
    if missing and not args.allow_placeholder:
        print(f'[ERROR] missing mapped frames: {len(missing)} (first={missing[:10]}). Use --allow_placeholder to emit invalid placeholders.')
        sys.exit(2)

    print(f'[plan] seq={seq}')
    print(f'[plan] output_dir={out}')
    print(f'[plan] target_frames={len(target_indices)} mapped={len(by_idx)} missing={len(missing)}')

    if args.dry_run:
        print('[dry-run] no files written')
        return

    out.mkdir(parents=True, exist_ok=True)
    for idx in target_indices:
        payload = by_idx.get(idx, make_invalid_frame())
        dst = out / f'frame_{idx:06d}_mano_params.npz'
        np.savez_compressed(dst, **payload)

    print(f'[done] wrote {len(target_indices)} files to {out}')
    print('[mapping]')
    print('  input_hand_rot    <- input_hand_rot | pred_mano_global_orient | mano_global_orient | hand_rot')
    print('  input_hand_pca    <- input_hand_pca | pred_mano_hand_pose_pca | pred_mano_pca | hand_pca')
    print('  input_hand_transl <- input_hand_transl | pred_mano_transl | mano_transl | hand_transl')
    print('  is_mirror         <- is_mirror | mirror (default False)')
    print('[placeholder strategy] missing frame -> input_hand_rot=[None] + zero pca/transl + is_mirror=False')


if __name__ == '__main__':
    main()
