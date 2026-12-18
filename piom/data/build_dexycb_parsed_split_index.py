#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path


DEFAULT_PACKAGE_ROOT = Path('./_DATA/paper_repro/dexycb/derived/perception_packages_parsed')
DEFAULT_PARSED_ROOT = Path('./_DATA/paper_repro/dexycb/derived/piom_training_data/parsed_sequences')
DEFAULT_OUTPUT_ROOT = Path('./_DATA/paper_repro/dexycb/derived/piom_training_data/parsed_splits')
DEFAULT_RAW_ROOT = Path('./_DATA/paper_repro/dexycb/raw')

SUBJECTS = [
    '20200709-subject-01',
    '20200813-subject-02',
    '20200820-subject-03',
    '20200903-subject-04',
    '20200908-subject-05',
    '20200918-subject-06',
    '20200928-subject-07',
    '20201002-subject-08',
    '20201015-subject-09',
    '20201022-subject-10',
]

SERIALS = [
    '836212060125',
    '839512060362',
    '840412060917',
    '841412060263',
    '932122060857',
    '932122060861',
    '932122061900',
    '932122062010',
]


def official_indices(setup: str, split: str) -> tuple[list[int], list[int], list[int]]:
    if setup == 's0':
        if split == 'train':
            return list(range(10)), list(range(8)), [i for i in range(100) if i % 5 != 4]
        if split == 'val':
            return [0, 1], list(range(8)), [i for i in range(100) if i % 5 == 4]
        if split == 'test':
            return [2, 3, 4, 5, 6, 7, 8, 9], list(range(8)), [i for i in range(100) if i % 5 == 4]
    if setup == 's1':
        if split == 'train':
            return [0, 1, 2, 3, 4, 5, 9], list(range(8)), list(range(100))
        if split == 'val':
            return [6], list(range(8)), list(range(100))
        if split == 'test':
            return [7, 8], list(range(8)), list(range(100))
    if setup == 's2':
        if split == 'train':
            return list(range(10)), [0, 1, 2, 3, 4, 5], list(range(100))
        if split == 'val':
            return list(range(10)), [6], list(range(100))
        if split == 'test':
            return list(range(10)), [7], list(range(100))
    if setup == 's3':
        if split == 'train':
            return list(range(10)), list(range(8)), [i for i in range(100) if i // 5 not in (3, 7, 11, 15, 19)]
        if split == 'val':
            return list(range(10)), list(range(8)), [i for i in range(100) if i // 5 in (3, 19)]
        if split == 'test':
            return list(range(10)), list(range(8)), [i for i in range(100) if i // 5 in (7, 11, 15)]
    raise KeyError(f'unsupported setup/split: {setup}_{split}')


def load_manifest(package_dir: Path) -> dict:
    return json.loads((package_dir / 'manifest.json').read_text(encoding='utf-8'))


def sequence_idx_for_subject(raw_root: Path, subject_name: str, sequence_short: str) -> int:
    raw_subject_dir = raw_root / subject_name
    seqs = sorted([p.name for p in raw_subject_dir.iterdir() if p.is_dir()])
    return seqs.index(sequence_short)


def memberships(subject_name: str, sequence_idx: int, camera_serial: str) -> list[str]:
    subject_idx = SUBJECTS.index(subject_name)
    serial_idx = SERIALS.index(camera_serial)
    names: list[str] = []
    for setup in ('s0', 's1', 's2', 's3'):
        for split in ('train', 'val', 'test'):
            subject_ind, serial_ind, sequence_ind = official_indices(setup, split)
            if subject_idx in subject_ind and serial_idx in serial_ind and sequence_idx in sequence_ind:
                names.append(f'{setup}_{split}')
    return names


def main() -> None:
    ap = argparse.ArgumentParser(description='Build official DexYCB split index for parsed-side packages/sequences')
    ap.add_argument('--package_root', default=str(DEFAULT_PACKAGE_ROOT))
    ap.add_argument('--parsed_root', default=str(DEFAULT_PARSED_ROOT))
    ap.add_argument('--output_root', default=str(DEFAULT_OUTPUT_ROOT))
    ap.add_argument('--raw_root', default=str(DEFAULT_RAW_ROOT))
    ap.add_argument('--limit', type=int, default=0, help='0 means no limit')
    args = ap.parse_args()

    package_root = Path(args.package_root).resolve()
    parsed_root = Path(args.parsed_root).resolve()
    output_root = Path(args.output_root).resolve()
    raw_root = Path(args.raw_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    packages = sorted([p for p in package_root.iterdir() if p.is_dir()])
    if args.limit > 0:
        packages = packages[: args.limit]
    if not packages:
        raise RuntimeError(f'no package dirs under: {package_root}')

    items: list[dict[str, object]] = []
    split_map: dict[str, list[dict[str, object]]] = {f'{s}_{t}': [] for s in ('s0', 's1', 's2', 's3') for t in ('train', 'val', 'test')}

    for package_dir in packages:
        manifest = load_manifest(package_dir)
        sequence_name = str(manifest['sequence_name'])
        subject_name, sequence_short = sequence_name.split('/')
        camera_serial = str(manifest['camera_serial'])
        sequence_idx = sequence_idx_for_subject(raw_root, subject_name, sequence_short)
        split_names = memberships(subject_name, sequence_idx, camera_serial)
        parsed_sequence_file = parsed_root / f'{package_dir.name}.npz'
        item = {
            'sequence_id': package_dir.name,
            'sequence_name': sequence_name,
            'subject_name': subject_name,
            'sequence_short': sequence_short,
            'sequence_idx': sequence_idx,
            'camera_serial': camera_serial,
            'split_memberships': split_names,
            'package_dir': str(package_dir),
            'has_parsed_sequence': parsed_sequence_file.exists(),
            'parsed_sequence_file': str(parsed_sequence_file) if parsed_sequence_file.exists() else None,
        }
        items.append(item)
        for split_name in split_names:
            split_map[split_name].append({
                'sequence_id': package_dir.name,
                'package_dir': str(package_dir),
                'parsed_sequence_file': str(parsed_sequence_file) if parsed_sequence_file.exists() else None,
            })

    index = {
        'generated_at_utc': datetime.now(timezone.utc).isoformat(),
        'package_root': str(package_root),
        'parsed_root': str(parsed_root),
        'package_count': len(items),
        'items': items,
        'split_counts': {k: len(v) for k, v in split_map.items()},
    }
    (output_root / 'official_parsed_split_index.json').write_text(json.dumps(index, indent=2, ensure_ascii=False), encoding='utf-8')
    for split_name, rows in split_map.items():
        (output_root / f'{split_name}.json').write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding='utf-8')

    print(output_root / 'official_parsed_split_index.json')
    print(json.dumps(index['split_counts'], ensure_ascii=False))


if __name__ == '__main__':
    main()
