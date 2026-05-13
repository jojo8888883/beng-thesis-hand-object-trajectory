#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]
VALIDATOR = REPO_ROOT / 'perception' / 'validation' / 'validate_piom_package.py'
DEFAULT_SUMMARY_ROOT = Path('./_DATA/paper_repro/dexycb/derived/eval_cache')
DEFAULT_RAW_ROOT = Path('./_DATA/paper_repro/dexycb/raw')
DEFAULT_TOOLKIT_ROOT = Path('./_DATA/paper_repro/dexycb/toolkit/dex-ycb-toolkit')
DEFAULT_PACKAGE_ROOT = Path('./_DATA/paper_repro/derived/perception_packages/dexycb')
DEFAULT_MANO_MODELS_ROOT = Path('./assets/mano_v1_2/models')


def load_export_helpers():
    from export_dexycb_sequence_to_package import (
        DEFAULT_MANO_MODELS_ROOT,
        DEFAULT_PACKAGE_ROOT,
        DEFAULT_RAW_ROOT,
        DEFAULT_TOOLKIT_ROOT,
        build_sequence_id,
        export_sequence,
    )
    return {
        'DEFAULT_MANO_MODELS_ROOT': DEFAULT_MANO_MODELS_ROOT,
        'DEFAULT_PACKAGE_ROOT': DEFAULT_PACKAGE_ROOT,
        'DEFAULT_RAW_ROOT': DEFAULT_RAW_ROOT,
        'DEFAULT_TOOLKIT_ROOT': DEFAULT_TOOLKIT_ROOT,
        'build_sequence_id': build_sequence_id,
        'export_sequence': export_sequence,
    }


def list_sequences(subject_dir: Path) -> list[Path]:
    return sorted([p for p in subject_dir.iterdir() if p.is_dir()])


def list_cameras(sequence_dir: Path) -> list[str]:
    return sorted([p.name for p in sequence_dir.iterdir() if p.is_dir() and p.name.isdigit()])


def validate_package_dir(package_dir: Path, strict_shape: bool) -> tuple[bool, str]:
    cmd = [
        sys.executable,
        str(VALIDATOR),
        '--package_dir',
        str(package_dir),
        '--mode',
        'brief',
    ]
    if strict_shape:
        cmd.append('--strict-shape')
    proc = subprocess.run(cmd, capture_output=True, text=True)
    output = (proc.stdout + proc.stderr).strip()
    return proc.returncode == 0, output


def main() -> None:
    ap = argparse.ArgumentParser(description='Batch-export DexYCB packages from one subject')
    ap.add_argument('--raw_root', default=str(DEFAULT_RAW_ROOT))
    ap.add_argument('--toolkit_root', default=str(DEFAULT_TOOLKIT_ROOT))
    ap.add_argument('--package_root', default=str(DEFAULT_PACKAGE_ROOT))
    ap.add_argument('--mano_models_root', default=str(DEFAULT_MANO_MODELS_ROOT))
    ap.add_argument('--subject_name', required=True, help='Example: 20200709-subject-01')
    ap.add_argument('--camera_mode', choices=['first', 'all'], default='first')
    ap.add_argument('--limit_sequences', type=int, default=0, help='0 means no limit')
    ap.add_argument('--skip_existing', action='store_true')
    ap.add_argument('--validate', action='store_true')
    ap.add_argument('--strict_shape', action='store_true')
    ap.add_argument('--summary_root', default=str(DEFAULT_SUMMARY_ROOT))
    args = ap.parse_args()
    helpers = load_export_helpers()

    raw_root = Path(args.raw_root).resolve()
    package_root = Path(args.package_root).resolve()
    subject_dir = raw_root / args.subject_name
    if not subject_dir.exists():
        raise FileNotFoundError(f'missing subject dir: {subject_dir}')

    sequences = list_sequences(subject_dir)
    if args.limit_sequences > 0:
        sequences = sequences[: args.limit_sequences]
    if not sequences:
        raise RuntimeError(f'no sequences under subject dir: {subject_dir}')

    run_items: list[dict[str, object]] = []
    failures = 0
    exported = 0
    skipped = 0

    for sequence_dir in sequences:
        cameras = list_cameras(sequence_dir)
        if not cameras:
            run_items.append({
                'sequence_name': f'{args.subject_name}/{sequence_dir.name}',
                'status': 'failed',
                'reason': 'no_camera_dirs',
            })
            failures += 1
            continue
        if args.camera_mode == 'first':
            cameras = cameras[:1]

        for camera_serial in cameras:
            sequence_name = f'{args.subject_name}/{sequence_dir.name}'
            sequence_id = helpers['build_sequence_id'](sequence_name, camera_serial)
            package_dir = package_root / sequence_id

            if args.skip_existing and package_dir.exists():
                run_items.append({
                    'sequence_name': sequence_name,
                    'camera_serial': camera_serial,
                    'sequence_id': sequence_id,
                    'package_dir': str(package_dir),
                    'status': 'skipped_existing',
                })
                skipped += 1
                continue

            try:
                out_dir = helpers['export_sequence'](
                    argparse.Namespace(
                        raw_root=str(raw_root),
                        toolkit_root=args.toolkit_root,
                        package_root=args.package_root,
                        mano_models_root=args.mano_models_root,
                        sequence_name=sequence_name,
                        camera_serial=camera_serial,
                    )
                )
                item: dict[str, object] = {
                    'sequence_name': sequence_name,
                    'camera_serial': camera_serial,
                    'sequence_id': sequence_id,
                    'package_dir': str(out_dir),
                    'status': 'exported',
                }
                exported += 1

                if args.validate:
                    ok, output = validate_package_dir(out_dir, strict_shape=args.strict_shape)
                    item['validation_ok'] = ok
                    item['validation_output'] = output
                    if not ok:
                        item['status'] = 'validation_failed'
                        failures += 1
                run_items.append(item)
            except Exception as exc:
                failures += 1
                run_items.append({
                    'sequence_name': sequence_name,
                    'camera_serial': camera_serial,
                    'sequence_id': sequence_id,
                    'status': 'failed',
                    'reason': str(exc),
                })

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
    summary_path = summary_root / f'batch_export_{args.subject_name}__{args.camera_mode}.json'
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    print(summary_path)
    print(json.dumps({
        'exported_count': exported,
        'skipped_count': skipped,
        'failure_count': failures,
    }, ensure_ascii=False))

    if failures:
        sys.exit(1)


if __name__ == '__main__':
    main()
