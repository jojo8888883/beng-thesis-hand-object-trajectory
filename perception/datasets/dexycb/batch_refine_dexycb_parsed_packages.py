#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


REPO_ROOT = Path('.')
PYTHON = 'python'
REFINE_HAND = REPO_ROOT / 'perception' / 'datasets' / 'dexycb' / 'refine_hamer_hand_sequence_with_depth.py'
EXPORT_PARSED_PACKAGE = REPO_ROOT / 'perception' / 'datasets' / 'dexycb' / 'export_dexycb_parsed_sequence_to_package.py'
VALIDATOR = REPO_ROOT / 'perception' / 'validation' / 'validate_piom_package.py'

DEFAULT_RAW_ROOT = Path('./_DATA/paper_repro/dexycb/raw')
DEFAULT_REFINED_HAND_SEQUENCE_ROOT = Path('./_DATA/paper_repro/dexycb/derived/hamer_hand_sequences_refined')
DEFAULT_PARSED_PACKAGE_ROOT = Path('./_DATA/paper_repro/dexycb/derived/perception_packages_parsed')
DEFAULT_SUMMARY_ROOT = Path('./_DATA/paper_repro/dexycb/derived/eval_cache')


def build_sequence_id(sequence_name: str, camera_serial: str) -> str:
    return f"{sequence_name.strip('/').replace('/', '__')}__{camera_serial}"


def list_sequences(subject_dir: Path) -> list[Path]:
    return sorted([p for p in subject_dir.iterdir() if p.is_dir()])


def list_cameras(sequence_dir: Path) -> list[str]:
    return sorted([p.name for p in sequence_dir.iterdir() if p.is_dir() and p.name.isdigit()])


def run_cmd(cmd: list[str]) -> str:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    output = (proc.stdout + proc.stderr).strip()
    if proc.returncode != 0:
        raise RuntimeError(output or f'command failed: {" ".join(cmd)}')
    return output


def validate_package_dir(package_dir: Path, strict_shape: bool) -> tuple[bool, str]:
    cmd = [PYTHON, str(VALIDATOR), '--package_dir', str(package_dir), '--mode', 'brief']
    if strict_shape:
        cmd.append('--strict-shape')
    proc = subprocess.run(cmd, capture_output=True, text=True)
    output = (proc.stdout + proc.stderr).strip()
    return proc.returncode == 0, output


def main() -> None:
    ap = argparse.ArgumentParser(description='Batch-upgrade existing DexYCB parsed-side packages with refined HaMeR hand trajectories')
    ap.add_argument('--subject_name', required=True, help='Example: 20200709-subject-01')
    ap.add_argument('--raw_root', default=str(DEFAULT_RAW_ROOT))
    ap.add_argument('--camera_mode', choices=['first', 'all'], default='first')
    ap.add_argument('--limit_sequences', type=int, default=0, help='0 means no limit')
    ap.add_argument('--skip_existing', action='store_true')
    ap.add_argument('--validate', action='store_true')
    ap.add_argument('--strict_shape', action='store_true')
    ap.add_argument('--refined_hand_sequence_root', default=str(DEFAULT_REFINED_HAND_SEQUENCE_ROOT))
    ap.add_argument('--parsed_package_root', default=str(DEFAULT_PARSED_PACKAGE_ROOT))
    ap.add_argument('--summary_root', default=str(DEFAULT_SUMMARY_ROOT))
    args = ap.parse_args()

    raw_root = Path(args.raw_root).resolve()
    subject_dir = raw_root / args.subject_name
    if not subject_dir.exists():
        raise FileNotFoundError(f'missing subject dir: {subject_dir}')

    refined_hand_sequence_root = Path(args.refined_hand_sequence_root).resolve()
    parsed_package_root = Path(args.parsed_package_root).resolve()

    sequences = list_sequences(subject_dir)
    if args.limit_sequences > 0:
        sequences = sequences[: args.limit_sequences]
    if not sequences:
        raise RuntimeError(f'no sequences under subject dir: {subject_dir}')

    run_items: list[dict[str, object]] = []
    exported = 0
    skipped = 0
    failures = 0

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

        for camera_serial in cameras:
            sequence_name = f'{args.subject_name}/{sequence_dir.name}'
            sequence_id = build_sequence_id(sequence_name, camera_serial)
            refined_path = refined_hand_sequence_root / f'{sequence_id}.npz'
            package_dir = parsed_package_root / sequence_id
            item: dict[str, object] = {
                'sequence_name': sequence_name,
                'camera_serial': camera_serial,
                'sequence_id': sequence_id,
                'refined_hand_sequence_file': str(refined_path),
                'parsed_package_dir': str(package_dir),
            }

            if args.skip_existing and refined_path.exists() and (package_dir / 'manifest.json').exists():
                item['status'] = 'skipped_existing'
                skipped += 1
                run_items.append(item)
                continue

            try:
                run_cmd([
                    PYTHON, str(REFINE_HAND),
                    '--sequence_id', sequence_id,
                    '--output_root', str(refined_hand_sequence_root),
                ])
                run_cmd([
                    PYTHON, str(EXPORT_PARSED_PACKAGE),
                    '--sequence_id', sequence_id,
                    '--hand_sequence_root', str(refined_hand_sequence_root),
                    '--output_root', str(parsed_package_root),
                ])
                item['status'] = 'exported'
                exported += 1
                if args.validate:
                    ok, output = validate_package_dir(package_dir, strict_shape=args.strict_shape)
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
    summary_path = summary_root / f'batch_refine_parsed_{args.subject_name}__{args.camera_mode}.json'
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    print(summary_path)
    print(json.dumps({'exported_count': exported, 'skipped_count': skipped, 'failure_count': failures}, ensure_ascii=False))
    if failures:
        sys.exit(1)


if __name__ == '__main__':
    main()
