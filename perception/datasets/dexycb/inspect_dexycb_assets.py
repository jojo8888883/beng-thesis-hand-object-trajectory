#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

SUBJECT_PREFIX = '2020'
DEFAULT_RAW_ROOT = Path('./_DATA/paper_repro/dexycb/raw')
DEFAULT_ANNOT_ROOT = Path('./_DATA/paper_repro/dexycb/annotations')
DEFAULT_TOOLKIT_ROOT = Path('./_DATA/paper_repro/dexycb/toolkit/dex-ycb-toolkit')
DEFAULT_PACKAGE_ROOT = Path('./_DATA/paper_repro/derived/perception_packages/dexycb')


def summarize_subjects(raw_root: Path) -> dict[str, object]:
    subjects = sorted([p for p in raw_root.iterdir() if p.is_dir() and p.name.startswith(SUBJECT_PREFIX)])
    subject_count = len(subjects)
    sequence_count = 0
    sample_sequences: list[str] = []
    camera_examples: dict[str, list[str]] = {}

    for subject in subjects:
        sequences = sorted([p for p in subject.iterdir() if p.is_dir()])
        sequence_count += len(sequences)
        for seq in sequences[:2]:
            if len(sample_sequences) < 8:
                sample_sequences.append(f'{subject.name}/{seq.name}')
            cameras = sorted([p.name for p in seq.iterdir() if p.is_dir() and p.name.isdigit()])
            if cameras and len(camera_examples) < 4:
                camera_examples[f'{subject.name}/{seq.name}'] = cameras[:4]

    return {
        'subject_count': subject_count,
        'sequence_count': sequence_count,
        'sample_sequences': sample_sequences,
        'camera_examples': camera_examples,
    }


def dir_nonempty(path: Path) -> bool:
    return path.exists() and path.is_dir() and any(path.iterdir())


def main() -> None:
    ap = argparse.ArgumentParser(description='Inspect DexYCB local asset closure for paper reproduction')
    ap.add_argument('--raw_root', default=str(DEFAULT_RAW_ROOT))
    ap.add_argument('--annotations_root', default=str(DEFAULT_ANNOT_ROOT))
    ap.add_argument('--toolkit_root', default=str(DEFAULT_TOOLKIT_ROOT))
    ap.add_argument('--package_root', default=str(DEFAULT_PACKAGE_ROOT))
    ap.add_argument('--mode', choices=['brief', 'detail'], default='brief')
    args = ap.parse_args()

    raw_root = Path(args.raw_root).resolve()
    annotations_root = Path(args.annotations_root).resolve()
    toolkit_root = Path(args.toolkit_root).resolve()
    package_root = Path(args.package_root).resolve()

    report: dict[str, object] = {
        'raw_root': str(raw_root),
        'annotations_root': str(annotations_root),
        'toolkit_root': str(toolkit_root),
        'package_root': str(package_root),
    }

    blockers: list[str] = []
    infos: list[str] = []

    if not raw_root.exists():
        blockers.append(f'missing raw_root: {raw_root}')
    else:
        infos.append(f'ok raw_root: {raw_root}')
        for required in ('calibration', 'models'):
            path = raw_root / required
            if not path.exists():
                blockers.append(f'missing raw subdir: {path}')
            else:
                infos.append(f'ok raw subdir: {path}')
        report['raw_summary'] = summarize_subjects(raw_root)

    if annotations_root.exists():
        infos.append(f'ok annotations_root: {annotations_root}')
    else:
        infos.append(f'annotations_root not present yet: {annotations_root}')

    if not toolkit_root.exists():
        blockers.append(f'missing toolkit_root: {toolkit_root}')
    else:
        infos.append(f'ok toolkit_root: {toolkit_root}')
        toolkit_checks = {
            'README.md': toolkit_root / 'README.md',
            'dex_ycb_toolkit': toolkit_root / 'dex_ycb_toolkit',
            'manopth': toolkit_root / 'manopth',
            'bop_toolkit': toolkit_root / 'bop_toolkit',
            'freihand': toolkit_root / 'freihand',
        }
        tk_report = {}
        for label, path in toolkit_checks.items():
            ok = path.exists() and (path.is_file() or dir_nonempty(path))
            tk_report[label] = {'path': str(path), 'ok': ok}
            if ok:
                infos.append(f'ok toolkit asset: {label} -> {path}')
            else:
                blockers.append(f'missing or empty toolkit asset: {label} -> {path}')
        report['toolkit_checks'] = tk_report

    report['ready_for_export'] = not blockers
    report['infos'] = infos
    report['blockers'] = blockers

    if args.mode == 'detail':
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print(f"ready_for_export={report['ready_for_export']}")
        for line in infos:
            print(f'INFO: {line}')
        for line in blockers:
            print(f'BLOCKER: {line}')
        raw_summary = report.get('raw_summary')
        if isinstance(raw_summary, dict):
            print('SUMMARY:', json.dumps(raw_summary, ensure_ascii=False))

    sys.exit(0 if not blockers else 2)


if __name__ == '__main__':
    main()
