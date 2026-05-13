#!/usr/bin/env python3
import argparse
import json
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
            print('FAIL: numpy is required for PIOM-ready package validation. Please run in env with numpy.')
            print(f'detail: {e}')
            sys.exit(2)
    return NP


def shape_str(x):
    try:
        return str(tuple(x.shape))
    except Exception:
        return 'N/A'


def fail_or_warn(msg, fails, warns, strict=False):
    if strict:
        fails.append(msg)
    else:
        warns.append(msg)


def check_file(path: Path, label: str, fails, infos):
    if not path.exists() or not path.is_file():
        fails.append(f'missing file: {label} -> {path}')
        return False
    infos.append(f'ok file: {label} -> {path}')
    return True


def load_json(path: Path, fails):
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except Exception as e:
        fails.append(f'manifest load failed: {path}: {e}')
        return None


def load_npz(path: Path, label: str, fails):
    np = get_np()
    try:
        return np.load(path, allow_pickle=True)
    except Exception as e:
        fails.append(f'{label} load failed: {path.name}: {e}')
        return None


def check_required_dict_fields(d, required, label, fails):
    for k in required:
        if k not in d:
            fails.append(f'{label} missing field: {k}')


def check_required_npz_fields(d, required, label, fails):
    for k in required:
        if k not in d.files:
            fails.append(f'{label} missing key: {k}')


def as_int(value, label, fails):
    try:
        return int(value)
    except Exception:
        fails.append(f'{label} is not int-like: {value!r}')
        return None


def validate_manifest(manifest, package_dir: Path, fails, warns, infos):
    required = [
        'source_line', 'sequence_id', 'object_name', 'object_mesh_path', 'num_frames',
        'image_width', 'image_height', 'units', 'coord_system', 'rgb_dir', 'depth_dir',
        'has_gt', 'has_dense_depth', 'camera_file', 'hand_file', 'object_file', 'points_file',
    ]
    check_required_dict_fields(manifest, required, 'manifest', fails)
    if any(k not in manifest for k in required):
        return None

    if manifest['source_line'] not in {'dexycb', 'sora'}:
        fails.append(f"manifest source_line must be 'dexycb' or 'sora', got {manifest['source_line']!r}")

    if manifest['units'] != 'meter':
        fail_or_warn(f"manifest units should be 'meter', got {manifest['units']!r}", fails, warns, strict=False)

    num_frames = as_int(manifest['num_frames'], 'manifest.num_frames', fails)
    width = as_int(manifest['image_width'], 'manifest.image_width', fails)
    height = as_int(manifest['image_height'], 'manifest.image_height', fails)
    if width is not None and width <= 0:
        fails.append(f'manifest.image_width must be > 0, got {width}')
    if height is not None and height <= 0:
        fails.append(f'manifest.image_height must be > 0, got {height}')
    if num_frames is not None and num_frames <= 0:
        fails.append(f'manifest.num_frames must be > 0, got {num_frames}')

    for key in ['camera_file', 'hand_file', 'object_file', 'points_file']:
        expected = package_dir / manifest[key]
        if expected.name != manifest[key]:
            fail_or_warn(f'manifest {key} should be a basename, got {manifest[key]!r}', fails, warns, strict=False)
        infos.append(f'manifest {key}: {expected}')

    return num_frames


def validate_camera(camera, num_frames, fails, warns, infos, strict_shape=False):
    check_required_npz_fields(camera, ['K', 'frame_ids', 'image_size'], 'camera.npz', fails)
    if any(k not in camera.files for k in ['K', 'frame_ids', 'image_size']):
        return

    K = camera['K']
    frame_ids = camera['frame_ids']
    image_size = camera['image_size']
    infos.append(f'camera: K{shape_str(K)} frame_ids{shape_str(frame_ids)} image_size{shape_str(image_size)}')

    ok_k = (K.ndim == 3 and K.shape[-2:] == (3, 3) and K.shape[0] in (1, num_frames))
    ok_frame_ids = (frame_ids.ndim == 1 and frame_ids.shape[0] == num_frames)
    ok_image_size = (image_size.shape == (2,))

    if strict_shape and not ok_k:
        fails.append(f'camera strict shape fail: K expected (1,3,3) or (T,3,3), got {K.shape}')
    elif not ok_k:
        warns.append(f'camera recommended K shape (1,3,3) or (T,3,3), got {K.shape}')

    if strict_shape and not ok_frame_ids:
        fails.append(f'camera strict shape fail: frame_ids expected (T,), got {frame_ids.shape}')
    elif not ok_frame_ids:
        warns.append(f'camera recommended frame_ids shape (T,), got {frame_ids.shape}')

    if strict_shape and not ok_image_size:
        fails.append(f'camera strict shape fail: image_size expected (2,), got {image_size.shape}')
    elif not ok_image_size:
        warns.append(f'camera recommended image_size shape (2,), got {image_size.shape}')


def validate_hand(hand, num_frames, fails, warns, infos, strict_shape=False):
    required = ['cam_T_wrist', 'mano_pose', 'mano_shape', 'hand_joints_3d', 'hand_valid_mask']
    check_required_npz_fields(hand, required, 'hand.npz', fails)
    if any(k not in hand.files for k in required):
        return

    cam_T_wrist = hand['cam_T_wrist']
    mano_pose = hand['mano_pose']
    mano_shape = hand['mano_shape']
    hand_joints_3d = hand['hand_joints_3d']
    hand_valid_mask = hand['hand_valid_mask']
    infos.append(
        'hand: '
        f'cam_T_wrist{shape_str(cam_T_wrist)} mano_pose{shape_str(mano_pose)} '
        f'mano_shape{shape_str(mano_shape)} hand_joints_3d{shape_str(hand_joints_3d)} '
        f'hand_valid_mask{shape_str(hand_valid_mask)}'
    )

    checks = [
        ('cam_T_wrist', cam_T_wrist.ndim == 3 and cam_T_wrist.shape == (num_frames, 4, 4), cam_T_wrist.shape),
        ('mano_pose', mano_pose.ndim >= 2 and mano_pose.shape[0] == num_frames, mano_pose.shape),
        ('mano_shape', mano_shape.ndim in (1, 2) and (mano_shape.shape == (10,) or mano_shape.shape == (num_frames, 10)), mano_shape.shape),
        ('hand_joints_3d', hand_joints_3d.ndim == 3 and hand_joints_3d.shape[0] == num_frames and hand_joints_3d.shape[-1] == 3, hand_joints_3d.shape),
        ('hand_valid_mask', hand_valid_mask.ndim == 1 and hand_valid_mask.shape[0] == num_frames, hand_valid_mask.shape),
    ]
    for label, ok, shape in checks:
        if strict_shape and not ok:
            fails.append(f'hand strict shape fail: {label} got {shape}')
        elif not ok:
            warns.append(f'hand recommended shape mismatch: {label} got {shape}')


def validate_object(obj, num_frames, fails, warns, infos, strict_shape=False):
    required = ['cam_T_object', 'object_valid_mask', 'object_name']
    check_required_npz_fields(obj, required, 'object.npz', fails)
    if any(k not in obj.files for k in required):
        return

    cam_T_object = obj['cam_T_object']
    object_valid_mask = obj['object_valid_mask']
    object_name = obj['object_name']
    infos.append(
        'object: '
        f'cam_T_object{shape_str(cam_T_object)} object_valid_mask{shape_str(object_valid_mask)} '
        f'object_name{shape_str(object_name)}'
    )

    checks = [
        ('cam_T_object', cam_T_object.ndim == 3 and cam_T_object.shape == (num_frames, 4, 4), cam_T_object.shape),
        ('object_valid_mask', object_valid_mask.ndim == 1 and object_valid_mask.shape[0] == num_frames, object_valid_mask.shape),
    ]
    for label, ok, shape in checks:
        if strict_shape and not ok:
            fails.append(f'object strict shape fail: {label} got {shape}')
        elif not ok:
            warns.append(f'object recommended shape mismatch: {label} got {shape}')


def validate_points(points, num_frames, fails, warns, infos, strict_shape=False):
    required = ['hand_pcd', 'object_pcd', 'depth_valid_mask']
    check_required_npz_fields(points, required, 'points.npz', fails)
    if any(k not in points.files for k in required):
        return

    hand_pcd = points['hand_pcd']
    object_pcd = points['object_pcd']
    depth_valid_mask = points['depth_valid_mask']
    infos.append(
        'points: '
        f'hand_pcd{shape_str(hand_pcd)} object_pcd{shape_str(object_pcd)} '
        f'depth_valid_mask{shape_str(depth_valid_mask)}'
    )

    checks = [
        ('hand_pcd', hand_pcd.ndim == 3 and hand_pcd.shape[0] == num_frames and hand_pcd.shape[-1] == 3, hand_pcd.shape),
        ('object_pcd', object_pcd.ndim == 3 and object_pcd.shape[0] == num_frames and object_pcd.shape[-1] == 3, object_pcd.shape),
        ('depth_valid_mask', depth_valid_mask.ndim == 1 and depth_valid_mask.shape[0] == num_frames, depth_valid_mask.shape),
    ]
    for label, ok, shape in checks:
        if strict_shape and not ok:
            fails.append(f'points strict shape fail: {label} got {shape}')
        elif not ok:
            warns.append(f'points recommended shape mismatch: {label} got {shape}')


def main():
    ap = argparse.ArgumentParser(description='Validate PIOM-ready perception package contract')
    ap.add_argument('--package_dir', required=True, help='Path to one package directory')
    ap.add_argument('--mode', choices=['brief', 'detail'], default='brief', help='Output verbosity')
    ap.add_argument('--strict-shape', action='store_true', help='Treat recommended shapes as hard errors')
    ap.add_argument('--max-report', type=int, default=20, help='Max warnings/fails printed in brief mode')
    args = ap.parse_args()

    package_dir = Path(args.package_dir).resolve()
    fails, warns, infos = [], [], []
    if not package_dir.exists() or not package_dir.is_dir():
        print(f'FAIL: package_dir not found: {package_dir}')
        sys.exit(2)

    manifest_path = package_dir / 'manifest.json'
    camera_path = package_dir / 'camera.npz'
    hand_path = package_dir / 'hand.npz'
    object_path = package_dir / 'object.npz'
    points_path = package_dir / 'points.npz'

    ok = True
    for label, path in [
        ('manifest.json', manifest_path),
        ('camera.npz', camera_path),
        ('hand.npz', hand_path),
        ('object.npz', object_path),
        ('points.npz', points_path),
    ]:
        ok = check_file(path, label, fails, infos) and ok
    if not ok:
        print('FAIL: missing required package files')
        for item in fails:
            print('-', item)
        sys.exit(2)

    manifest = load_json(manifest_path, fails)
    if manifest is None:
        print('FAIL: manifest invalid')
        for item in fails:
            print('-', item)
        sys.exit(2)

    num_frames = validate_manifest(manifest, package_dir, fails, warns, infos)
    if num_frames is None:
        print('FAIL: manifest incomplete')
        for item in fails:
            print('-', item)
        sys.exit(2)

    camera = load_npz(camera_path, 'camera.npz', fails)
    hand = load_npz(hand_path, 'hand.npz', fails)
    obj = load_npz(object_path, 'object.npz', fails)
    points = load_npz(points_path, 'points.npz', fails)
    if any(x is None for x in [camera, hand, obj, points]):
        print('FAIL: package npz load failed')
        for item in fails:
            print('-', item)
        sys.exit(2)

    validate_camera(camera, num_frames, fails, warns, infos, strict_shape=args.strict_shape)
    validate_hand(hand, num_frames, fails, warns, infos, strict_shape=args.strict_shape)
    validate_object(obj, num_frames, fails, warns, infos, strict_shape=args.strict_shape)
    validate_points(points, num_frames, fails, warns, infos, strict_shape=args.strict_shape)

    if args.mode == 'detail':
        for item in infos:
            print('INFO:', item)
        for item in warns:
            print('WARN:', item)
        for item in fails:
            print('FAIL:', item)
    else:
        if infos:
            print(f'INFO: {len(infos)} checks passed')
        for item in warns[:args.max_report]:
            print('WARN:', item)
        if len(warns) > args.max_report:
            print(f'WARN: ... {len(warns) - args.max_report} more warnings truncated')
        for item in fails[:args.max_report]:
            print('FAIL:', item)
        if len(fails) > args.max_report:
            print(f'FAIL: ... {len(fails) - args.max_report} more failures truncated')

    if fails:
        print(f'SUMMARY: FAIL ({len(fails)} fails, {len(warns)} warnings)')
        sys.exit(2)

    print(f'SUMMARY: PASS ({len(warns)} warnings)')


if __name__ == '__main__':
    main()
