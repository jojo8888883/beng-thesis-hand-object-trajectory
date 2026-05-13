#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]
VALIDATOR = REPO_ROOT / 'perception' / 'validation' / 'validate_piom_package.py'
PREPARE_FP_SCENE = REPO_ROOT / 'perception' / 'datasets' / 'dexycb' / 'prepare_foundationpose_scene.py'
RUN_FP_DOCKER = REPO_ROOT / 'perception' / 'runners' / 'run_foundationpose_docker.py'
EXPORT_FP_OBJECT = REPO_ROOT / 'perception' / 'datasets' / 'dexycb' / 'export_foundationpose_object_sequence.py'
PREPARE_HAMER_SCENE = REPO_ROOT / 'perception' / 'datasets' / 'dexycb' / 'prepare_hamer_hand_scene.py'
HAMER_RUNNER = REPO_ROOT / 'perception' / 'runners' / 'hamer_bbox_side_runner.py'
EXPORT_HAMER_HAND = REPO_ROOT / 'perception' / 'datasets' / 'dexycb' / 'export_hamer_hand_sequence.py'
REFINE_HAMER_HAND = REPO_ROOT / 'perception' / 'datasets' / 'dexycb' / 'refine_hamer_hand_sequence_with_depth.py'
EXPORT_PARSED_PACKAGE = REPO_ROOT / 'perception' / 'datasets' / 'dexycb' / 'export_dexycb_parsed_sequence_to_package.py'

DEFAULT_SUMMARY_ROOT = Path('./_DATA/paper_repro/dexycb/derived/eval_cache')
DEFAULT_RAW_ROOT = Path('./_DATA/paper_repro/dexycb/raw')
DEFAULT_HAMER_SCENE_ROOT = Path('./_DATA/paper_repro/dexycb/derived/hamer_scenes')
DEFAULT_REFINED_HAND_SEQUENCE_ROOT = Path('./_DATA/paper_repro/dexycb/derived/hamer_hand_sequences_refined')
DEFAULT_PARSED_PACKAGE_ROOT = Path('./_DATA/paper_repro/dexycb/derived/perception_packages_parsed')
DEFAULT_HAMER_REPO = Path('./third-party/handobj_pose/hands/external/hamer_depth')
DEFAULT_HAMER_PYTHON = Path('python')
DEFAULT_HAMER_CHECKPOINT = DEFAULT_HAMER_REPO / '_DATA/hamer_ckpts/checkpoints/hamer.ckpt'


def build_sequence_id(sequence_name: str, camera_serial: str) -> str:
    return f"{sequence_name.strip('/').replace('/', '__')}__{camera_serial}"


def list_sequences(subject_dir: Path) -> list[Path]:
    return sorted([p for p in subject_dir.iterdir() if p.is_dir()])


def list_cameras(sequence_dir: Path) -> list[str]:
    return sorted([p.name for p in sequence_dir.iterdir() if p.is_dir() and p.name.isdigit()])


def filter_cameras(cameras: list[str], allowed: set[str] | None) -> list[str]:
    if not allowed:
        return cameras
    return [camera for camera in cameras if camera in allowed]


def filter_sequence_dirs(sequences: list[Path], allowed: set[str] | None) -> list[Path]:
    if not allowed:
        return sequences
    return [sequence for sequence in sequences if sequence.name in allowed]


def run_cmd(cmd: list[str], cwd: Path | None = None, env: dict[str, str] | None = None) -> str:
    proc = subprocess.run(cmd, cwd=str(cwd) if cwd else None, env=env, capture_output=True, text=True)
    output = (proc.stdout + proc.stderr).strip()
    if proc.returncode != 0:
        raise RuntimeError(output or f'command failed: {" ".join(cmd)}')
    return output


def validate_package_dir(python_bin: Path, package_dir: Path, strict_shape: bool) -> tuple[bool, str]:
    cmd = [str(python_bin), str(VALIDATOR), '--package_dir', str(package_dir), '--mode', 'brief']
    if strict_shape:
        cmd.append('--strict-shape')
    proc = subprocess.run(cmd, capture_output=True, text=True)
    output = (proc.stdout + proc.stderr).strip()
    return proc.returncode == 0, output


def main() -> None:
    ap = argparse.ArgumentParser(description='Batch-build DexYCB parsed-side packages for one subject')
    ap.add_argument('--subject_name', required=True, help='Example: 20200709-subject-01')
    ap.add_argument('--raw_root', default=str(DEFAULT_RAW_ROOT))
    ap.add_argument('--camera_mode', choices=['first', 'all'], default='first')
    ap.add_argument('--camera_serials', default='', help='Optional comma-separated camera serial whitelist')
    ap.add_argument('--sequence_dirs', default='', help='Optional comma-separated sequence directory whitelist (for targeted reruns)')
    ap.add_argument('--limit_sequences', type=int, default=0, help='0 means no limit')
    ap.add_argument('--skip_existing', action='store_true')
    ap.add_argument('--validate', action='store_true')
    ap.add_argument('--strict_shape', action='store_true')
    ap.add_argument('--summary_root', default=str(DEFAULT_SUMMARY_ROOT))
    ap.add_argument('--hamer_scene_root', default=str(DEFAULT_HAMER_SCENE_ROOT))
    ap.add_argument('--refined_hand_sequence_root', default=str(DEFAULT_REFINED_HAND_SEQUENCE_ROOT))
    ap.add_argument('--parsed_package_root', default=str(DEFAULT_PARSED_PACKAGE_ROOT))
    ap.add_argument('--hamer_python', default=str(DEFAULT_HAMER_PYTHON))
    ap.add_argument('--hamer_repo', default=str(DEFAULT_HAMER_REPO))
    ap.add_argument('--hamer_checkpoint', default=str(DEFAULT_HAMER_CHECKPOINT))
    ap.add_argument('--fp_gpus', default='all', help='Docker --gpus value forwarded to FoundationPose runner')
    args = ap.parse_args()

    raw_root = Path(args.raw_root).resolve()
    subject_dir = raw_root / args.subject_name
    if not subject_dir.exists():
        raise FileNotFoundError(f'missing subject dir: {subject_dir}')

    hamer_python = Path(args.hamer_python).resolve()
    hamer_repo = Path(args.hamer_repo).resolve()
    hamer_checkpoint = Path(args.hamer_checkpoint).resolve()
    parsed_package_root = Path(args.parsed_package_root).resolve()
    allowed_cameras = {camera.strip() for camera in args.camera_serials.split(',') if camera.strip()} or None
    allowed_sequence_dirs = {sequence.strip() for sequence in args.sequence_dirs.split(',') if sequence.strip()} or None

    sequences = list_sequences(subject_dir)
    sequences = filter_sequence_dirs(sequences, allowed_sequence_dirs)
    if args.limit_sequences > 0:
        sequences = sequences[: args.limit_sequences]
    if not sequences:
        raise RuntimeError(f'no sequences under subject dir: {subject_dir}')

    run_items: list[dict[str, object]] = []
    exported = 0
    skipped = 0
    failures = 0

    hamer_env = dict(os.environ)
    hamer_env['PYTHONPATH'] = str(hamer_repo)

    for sequence_dir in sequences:
        cameras = list_cameras(sequence_dir)
        if not cameras:
            failures += 1
            run_items.append({
                'sequence_name': f'{args.subject_name}/{sequence_dir.name}',
                'status': 'failed',
                'reason': 'no_camera_dirs',
            })
            continue
        if args.camera_mode == 'first':
            cameras = cameras[:1]
        cameras = filter_cameras(cameras, allowed_cameras)
        if not cameras:
            continue

        for camera_serial in cameras:
            sequence_name = f'{args.subject_name}/{sequence_dir.name}'
            sequence_id = build_sequence_id(sequence_name, camera_serial)
            package_dir = parsed_package_root / sequence_id
            item: dict[str, object] = {
                'sequence_name': sequence_name,
                'camera_serial': camera_serial,
                'sequence_id': sequence_id,
                'parsed_package_dir': str(package_dir),
            }

            if args.skip_existing and package_dir.exists():
                item['status'] = 'skipped_existing'
                skipped += 1
                run_items.append(item)
                continue

            try:
                run_cmd([str(hamer_python), str(PREPARE_FP_SCENE), '--sequence_name', sequence_name, '--camera_serial', camera_serial, '--overwrite'])
                scene_dir = Path('./_DATA/paper_repro/dexycb/derived/foundationpose_scenes') / sequence_id
                run_cmd([str(hamer_python), str(RUN_FP_DOCKER), '--scene_dir', str(scene_dir), '--gpus', args.fp_gpus, '--run'])
                run_cmd([str(hamer_python), str(EXPORT_FP_OBJECT), '--scene_dir', str(scene_dir)])

                run_cmd([str(hamer_python), str(PREPARE_HAMER_SCENE), '--sequence_name', sequence_name, '--camera_serial', camera_serial])
                hamer_scene_dir = Path(args.hamer_scene_root).resolve() / sequence_id
                run_cmd([
                    str(hamer_python), str(HAMER_RUNNER),
                    '--img_folder', str(hamer_scene_dir / 'rgb'),
                    '--bbox_json', str(hamer_scene_dir / 'bbox.json'),
                    '--side_json', str(hamer_scene_dir / 'side.json'),
                    '--out_folder', str(hamer_scene_dir / 'hamer_raw_output'),
                    '--checkpoint', str(hamer_checkpoint),
                ], cwd=hamer_repo, env=hamer_env)
                run_cmd([str(hamer_python), str(EXPORT_HAMER_HAND), '--scene_dir', str(hamer_scene_dir)], cwd=hamer_repo, env=hamer_env)
                run_cmd([
                    str(hamer_python), str(REFINE_HAMER_HAND),
                    '--sequence_id', sequence_id,
                    '--output_root', str(Path(args.refined_hand_sequence_root).resolve()),
                ], cwd=hamer_repo, env=hamer_env)
                run_cmd([
                    str(hamer_python), str(EXPORT_PARSED_PACKAGE),
                    '--sequence_id', sequence_id,
                    '--hand_sequence_root', str(Path(args.refined_hand_sequence_root).resolve()),
                ])

                item['status'] = 'exported'
                exported += 1
                if args.validate:
                    ok, output = validate_package_dir(hamer_python, package_dir, strict_shape=args.strict_shape)
                    item['validation_ok'] = ok
                    item['validation_output'] = output
                    if not ok:
                        item['status'] = 'validation_failed'
                        failures += 1
                run_items.append(item)
            except Exception as exc:
                failures += 1
                item['status'] = 'failed'
                item['reason'] = str(exc)
                run_items.append(item)

    summary = {
        'generated_at_utc': datetime.now(timezone.utc).isoformat(),
        'subject_name': args.subject_name,
        'camera_mode': args.camera_mode,
        'camera_serials': sorted(allowed_cameras) if allowed_cameras else [],
        'sequence_dirs': sorted(allowed_sequence_dirs) if allowed_sequence_dirs else [],
        'fp_gpus': args.fp_gpus,
        'sequence_count_requested': len(sequences),
        'exported_count': exported,
        'skipped_count': skipped,
        'failure_count': failures,
        'validate': bool(args.validate),
        'strict_shape': bool(args.strict_shape),
        'items': run_items,
    }

    summary_root = Path(args.summary_root).resolve()
    summary_root.mkdir(parents=True, exist_ok=True)
    summary_stem = f'batch_export_parsed_{args.subject_name}__{args.camera_mode}'
    if allowed_cameras:
        summary_stem = f"{summary_stem}__{'-'.join(sorted(allowed_cameras))}"
    summary_path = summary_root / f'{summary_stem}.json'
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    print(summary_path)
    print(json.dumps({'exported_count': exported, 'skipped_count': skipped, 'failure_count': failures}, ensure_ascii=False))
    if failures:
        sys.exit(1)


if __name__ == '__main__':
    main()
