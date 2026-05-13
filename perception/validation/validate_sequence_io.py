#!/usr/bin/env python3
import argparse
import re
import sys
from pathlib import Path

NP = None


def get_np():
    global NP
    if NP is None:
        try:
            import numpy as np
            NP = np
        except Exception as e:
            print('FAIL: numpy is required for npz validation. Please run in env with numpy.')
            print(f'detail: {e}')
            sys.exit(2)
    return NP


def parse_frame_index(name: str):
    m = re.search(r'(\d+)', name)
    return int(m.group(1)) if m else None


def shape_str(x):
    try:
        return str(tuple(x.shape))
    except Exception:
        return 'N/A'


def check_dir_exists(path: Path, label: str, fails, infos):
    if not path.exists() or not path.is_dir():
        fails.append(f"missing dir: {label} -> {path}")
    else:
        infos.append(f"ok dir: {label} -> {path}")


def check_file_exists(path: Path, label: str, fails, warns, infos, strict=False):
    if path.exists() and path.is_file():
        infos.append(f"ok file: {label} -> {path}")
        return
    msg = f"missing file: {label} -> {path}"
    if strict:
        fails.append(msg)
    else:
        warns.append(msg)


def validate_hamer_npz(f: Path, fails, warns, infos, strict_shape=False):
    np = get_np()
    try:
        d = np.load(f, allow_pickle=True)
    except Exception as e:
        fails.append(f"hamer load failed: {f.name}: {e}")
        return None

    required = ['input_hand_rot', 'input_hand_pca', 'input_hand_transl', 'is_mirror']
    for k in required:
        if k not in d.files:
            fails.append(f"hamer missing key '{k}': {f.name}")
    if any(k not in d.files for k in required):
        return None

    rot = d['input_hand_rot']
    pca = d['input_hand_pca']
    trn = d['input_hand_transl']

    is_invalid_placeholder = (
        getattr(rot, 'dtype', None) == object and rot.size == 1 and rot.reshape(-1)[0] is None
    )

    ok_rot = (rot.shape == (1, 3)) or is_invalid_placeholder
    ok_pca = (pca.shape == (1, 45))
    ok_trn = (trn.shape == (3,))

    infos.append(f"hamer {f.name}: rot{shape_str(rot)} pca{shape_str(pca)} transl{shape_str(trn)}")

    if strict_shape:
        if not ok_rot:
            fails.append(f"hamer strict shape fail input_hand_rot != (1,3): {f.name} got {rot.shape}")
        if not ok_pca:
            fails.append(f"hamer strict shape fail input_hand_pca != (1,45): {f.name} got {pca.shape}")
        if not ok_trn:
            fails.append(f"hamer strict shape fail input_hand_transl != (3,): {f.name} got {trn.shape}")
    else:
        if not ok_rot:
            warns.append(f"hamer recommended shape input_hand_rot (1,3), got {rot.shape}: {f.name}")
        if not ok_pca:
            warns.append(f"hamer recommended shape input_hand_pca (1,45), got {pca.shape}: {f.name}")
        if not ok_trn:
            warns.append(f"hamer recommended shape input_hand_transl (3,), got {trn.shape}: {f.name}")

    return parse_frame_index(f.stem)


def validate_fp_npz(f: Path, fails, warns, infos, strict_shape=False):
    np = get_np()
    try:
        d = np.load(f, allow_pickle=True)
    except Exception as e:
        fails.append(f"foundationpose load failed: {f.name}: {e}")
        return None

    required = ['pose', 'center_pose']
    for k in required:
        if k not in d.files:
            fails.append(f"foundationpose missing key '{k}': {f.name}")
    if any(k not in d.files for k in required):
        return None

    pose = d['pose']
    center_pose = d['center_pose']

    infos.append(f"foundationpose {f.name}: pose{shape_str(pose)} center_pose{shape_str(center_pose)}")

    ok_pose = (pose.shape == (4, 4))
    ok_center = (center_pose.shape == (4, 4))

    if strict_shape:
        if not ok_pose:
            fails.append(f"foundationpose strict shape fail pose != (4,4): {f.name} got {pose.shape}")
        if not ok_center:
            fails.append(f"foundationpose strict shape fail center_pose != (4,4): {f.name} got {center_pose.shape}")
    else:
        if not ok_pose:
            warns.append(f"foundationpose recommended pose shape (4,4), got {pose.shape}: {f.name}")
        if not ok_center:
            warns.append(f"foundationpose recommended center_pose shape (4,4), got {center_pose.shape}: {f.name}")

    return parse_frame_index(f.stem)


def validate_rgb_frame(f: Path, warns, infos):
    idx = parse_frame_index(f.stem)
    if idx is None:
        warns.append(f"rgb filename has no frame index: {f.name}")
    else:
        infos.append(f"rgb frame: {f.name}")
    return idx


def check_contiguous(label, indices, fails, warns, infos, strict=False):
    clean = [x for x in indices if x is not None]
    if not clean:
        msg = f"{label} has no parsable frame indices"
        (fails if strict else warns).append(msg)
        return

    uniq = sorted(set(clean))
    expected = list(range(uniq[0], uniq[-1] + 1))
    if uniq == expected:
        infos.append(f"ok contiguous indices: {label} [{uniq[0]}..{uniq[-1]}] ({len(uniq)} frames)")
        return

    missing = sorted(set(expected) - set(uniq))
    msg = f"{label} frame indices not contiguous: missing={missing[:10]} total_missing={len(missing)}"
    (fails if strict else warns).append(msg)


def compare_index_sets(base_label, base_indices, other_label, other_indices, fails, warns, infos, strict=False):
    base = sorted(set(x for x in base_indices if x is not None))
    other = sorted(set(x for x in other_indices if x is not None))
    if not base or not other:
        return
    if base == other:
        infos.append(f"ok index set match: {base_label} == {other_label} ({len(base)} frames)")
        return

    only_base = sorted(set(base) - set(other))
    only_other = sorted(set(other) - set(base))
    msg = (
        f"index set mismatch: {base_label} vs {other_label}; "
        f"only_{base_label}={only_base[:10]} ({len(only_base)}), "
        f"only_{other_label}={only_other[:10]} ({len(only_other)})"
    )
    (fails if strict else warns).append(msg)


def summarize_alignment(rgb_files, hamer_files, fp_files, rgb_idx, hidx, fidx, fails, warns, infos, strict=False):
    if rgb_files and hamer_files and len(rgb_files) != len(hamer_files):
        msg = f"file count mismatch: rgb={len(rgb_files)} hamer={len(hamer_files)}"
        (fails if strict else warns).append(msg)
    if rgb_files and fp_files and len(rgb_files) != len(fp_files):
        msg = f"file count mismatch: rgb={len(rgb_files)} foundationpose={len(fp_files)}"
        (fails if strict else warns).append(msg)
    if hamer_files and fp_files and len(hamer_files) != len(fp_files):
        msg = f"file count mismatch: hamer={len(hamer_files)} foundationpose={len(fp_files)}"
        (fails if strict else warns).append(msg)

    if rgb_files and hamer_files and len(rgb_files) == len(hamer_files):
        infos.append(f"ok file count: rgb == hamer == {len(rgb_files)}")
    if rgb_files and fp_files and len(rgb_files) == len(fp_files):
        infos.append(f"ok file count: rgb == foundationpose == {len(rgb_files)}")
    if hamer_files and fp_files and len(hamer_files) == len(fp_files):
        infos.append(f"ok file count: hamer == foundationpose == {len(hamer_files)}")

    check_contiguous('rgb', rgb_idx, fails, warns, infos, strict=strict)
    check_contiguous('hamer_output', hidx, fails, warns, infos, strict=strict)
    check_contiguous('foundationpose_output_mirror_fix', fidx, fails, warns, infos, strict=strict)

    compare_index_sets('rgb', rgb_idx, 'hamer', hidx, fails, warns, infos, strict=strict)
    compare_index_sets('rgb', rgb_idx, 'foundationpose', fidx, fails, warns, infos, strict=strict)
    compare_index_sets('hamer', hidx, 'foundationpose', fidx, fails, warns, infos, strict=strict)


def main():
    ap = argparse.ArgumentParser(description='Validate <seq_dir> IO contract for extract_input_data.py / HOIRN pipeline')
    ap.add_argument('--seq_dir', required=True, help='Sequence dir to validate')
    ap.add_argument('--mode', choices=['brief', 'detail'], default='brief', help='Output verbosity')
    ap.add_argument('--strict-shape', action='store_true', help='Treat recommended tensor shapes as hard errors')
    ap.add_argument('--strict', action='store_true', help='Enable stricter contract checks for metadata, counts and frame alignment')
    ap.add_argument('--max-report', type=int, default=20, help='Max warnings/fails printed in brief mode')
    args = ap.parse_args()

    seq = Path(args.seq_dir).resolve()
    rgb = seq / 'rgb'
    hamer = seq / 'hamer_output'
    fp = seq / 'foundationpose_output_mirror_fix'
    cam_k = seq / 'cam_K.txt'
    cad_info = seq / 'cad.info'

    fails, warns, infos = [], [], []

    if not seq.exists():
        print(f"FAIL: seq_dir not found: {seq}")
        sys.exit(2)

    check_dir_exists(rgb, 'rgb', fails, infos)
    check_dir_exists(hamer, 'hamer_output', fails, infos)
    check_dir_exists(fp, 'foundationpose_output_mirror_fix', fails, infos)
    check_file_exists(cam_k, 'cam_K.txt', fails, warns, infos, strict=args.strict)
    check_file_exists(cad_info, 'cad.info', fails, warns, infos, strict=args.strict)

    rgb_files = sorted(rgb.glob('frame_*')) if rgb.exists() else []
    hamer_files = sorted(hamer.glob('*_mano_params.npz')) if hamer.exists() else []
    fp_files = sorted(fp.glob('*_poses.npz')) if fp.exists() else []

    if rgb.exists() and not rgb_files:
        msg = f"rgb has no frame_* files: {rgb}"
        (fails if args.strict else warns).append(msg)
    if hamer.exists() and not hamer_files:
        fails.append(f"hamer_output has no '*_mano_params.npz': {hamer}")
    if fp.exists() and not fp_files:
        fails.append(f"foundationpose_output_mirror_fix has no '*_poses.npz': {fp}")

    rgb_idx = []
    for f in rgb_files:
        idx = validate_rgb_frame(f, warns, infos)
        if idx is not None:
            rgb_idx.append(idx)

    hidx = []
    for f in hamer_files:
        idx = validate_hamer_npz(f, fails, warns, infos, strict_shape=args.strict_shape)
        if idx is not None:
            hidx.append(idx)

    fidx = []
    for f in fp_files:
        idx = validate_fp_npz(f, fails, warns, infos, strict_shape=args.strict_shape)
        if idx is not None:
            fidx.append(idx)

    summarize_alignment(rgb_files, hamer_files, fp_files, rgb_idx, hidx, fidx, fails, warns, infos, strict=args.strict)

    passed = len(fails) == 0

    if args.mode == 'detail':
        print('=== INFO ===')
        for x in infos:
            print('-', x)
        print('=== WARN ===')
        for x in warns:
            print('-', x)
        print('=== FAIL ===')
        for x in fails:
            print('-', x)
    else:
        print(f"summary: infos={len(infos)} warns={len(warns)} fails={len(fails)}")
        if warns:
            print('warnings:')
            for x in warns[:args.max_report]:
                print('-', x)
            if len(warns) > args.max_report:
                print(f"... ({len(warns) - args.max_report} more)")
        if fails:
            print('failures:')
            for x in fails[:args.max_report]:
                print('-', x)
            if len(fails) > args.max_report:
                print(f"... ({len(fails) - args.max_report} more)")

    print('PASS' if passed else 'FAIL')
    sys.exit(0 if passed else 2)


if __name__ == '__main__':
    main()
