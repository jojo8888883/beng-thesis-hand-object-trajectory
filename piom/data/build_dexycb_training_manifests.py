#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

DEFAULT_GT_ROOT = Path('./_DATA/paper_repro/dexycb/derived/piom_training_data/gt_sequences')
DEFAULT_PERTURBED_ROOT = Path('./_DATA/paper_repro/dexycb/derived/piom_training_data/perturbed_sequences')
DEFAULT_PARSED_ROOT = Path('./_DATA/paper_repro/dexycb/derived/piom_training_data/parsed_sequences')
DEFAULT_GT_SPLIT_INDEX = Path('./_DATA/paper_repro/dexycb/derived/piom_training_data/splits/official_split_index.json')
DEFAULT_PARSED_SPLIT_INDEX = Path('./_DATA/paper_repro/dexycb/derived/piom_training_data/parsed_splits/official_parsed_split_index.json')
DEFAULT_OUTPUT_ROOT = Path('./_DATA/paper_repro/dexycb/derived/piom_training_data/manifests')
PERTURBATION_NAMES = (
    'high_gaussian',
    'hand_away_bias',
    'obj_cumulative_drift',
    'hand_joint_angle_noise',
)
OFFICIAL_SPLITS = tuple(f'{setup}_{split}' for setup in ('s0', 's1', 's2', 's3') for split in ('train', 'val', 'test'))


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding='utf-8'))


def load_sequence_object_name(sequence_file: Path) -> str:
    with np.load(sequence_file, allow_pickle=True) as data:
        value = data['object_name']
        if isinstance(value, np.ndarray):
            if value.shape == ():
                return str(value.item())
            raise RuntimeError(f'unexpected object_name shape in {sequence_file}: {value.shape}')
        return str(value)


def scan_perturbed_files(perturbed_root: Path) -> dict[str, dict[str, str]]:
    mapping: dict[str, dict[str, str]] = defaultdict(dict)
    for npz_path in sorted(perturbed_root.glob('*.npz')):
        matched = False
        for perturbation_name in PERTURBATION_NAMES:
            suffix = f'__{perturbation_name}.npz'
            if npz_path.name.endswith(suffix):
                sequence_id = npz_path.name[: -len(suffix)]
                mapping[sequence_id][perturbation_name] = str(npz_path)
                matched = True
                break
        if not matched:
            raise RuntimeError(f'unrecognized perturbed file name: {npz_path.name}')
    return dict(mapping)


def build_gt_meta(gt_index: dict) -> dict[str, dict[str, object]]:
    gt_by_id: dict[str, dict[str, object]] = {}
    for row in gt_index['items']:
        sequence_id = row['sequence_id']
        gt_sequence_file = Path(row['gt_sequence_file'])
        if not gt_sequence_file.exists():
            continue
        try:
            object_name = load_sequence_object_name(gt_sequence_file)
        except Exception:
            continue
        gt_by_id[sequence_id] = {
            'sequence_id': sequence_id,
            'sequence_name': row['sequence_name'],
            'camera_serial': row['camera_serial'],
            'object_name': object_name,
            'gt_sequence_file': str(gt_sequence_file),
            'split_memberships': list(row.get('split_memberships', [])),
        }
    return gt_by_id


def build_pretrain_manifest(gt_index: dict, gt_by_id: dict[str, dict[str, object]], perturbed_map: dict[str, dict[str, str]]) -> tuple[dict, dict[str, list[dict[str, object]]]]:
    items: list[dict[str, object]] = []
    split_rows: dict[str, list[dict[str, object]]] = {name: [] for name in OFFICIAL_SPLITS}
    missing_sequence_ids: list[str] = []
    missing_perturbations: dict[str, list[str]] = {}

    for row in gt_index['items']:
        sequence_id = row['sequence_id']
        if not row.get('has_gt_sequence'):
            continue
        gt_meta = gt_by_id.get(sequence_id)
        if gt_meta is None:
            raise RuntimeError(f'GT split index references missing GT item: {sequence_id}')
        memberships = list(gt_meta['split_memberships'])
        available = perturbed_map.get(sequence_id)
        if not available:
            missing_sequence_ids.append(sequence_id)
            continue
        missing = [name for name in PERTURBATION_NAMES if name not in available]
        if missing:
            missing_perturbations[sequence_id] = missing
        for perturbation_name, perturbed_file in sorted(available.items()):
            item = {
                'sequence_id': sequence_id,
                'sequence_name': gt_meta['sequence_name'],
                'camera_serial': gt_meta['camera_serial'],
                'object_name': gt_meta['object_name'],
                'gt_sequence_file': gt_meta['gt_sequence_file'],
                'perturbed_sequence_file': perturbed_file,
                'perturbation_name': perturbation_name,
                'split_memberships': memberships,
            }
            items.append(item)
            for split_name in memberships:
                split_rows[split_name].append(item)

    summary = {
        'kind': 'pretrain',
        'generated_at_utc': datetime.now(timezone.utc).isoformat(),
        'unique_item_count': len(items),
        'split_row_counts': {k: len(v) for k, v in split_rows.items()},
        'missing_sequence_count': len(missing_sequence_ids),
        'missing_sequence_ids': missing_sequence_ids,
        'missing_perturbations': missing_perturbations,
        'items': items,
    }
    return summary, split_rows


def build_finetune_manifest(gt_index: dict, parsed_index: dict, gt_by_id: dict[str, dict[str, object]]) -> tuple[dict, dict[str, list[dict[str, object]]]]:
    parsed_by_id = {row['sequence_id']: row for row in parsed_index['items']}
    items: list[dict[str, object]] = []
    split_rows: dict[str, list[dict[str, object]]] = {name: [] for name in OFFICIAL_SPLITS}
    missing_gt_sequence_ids: list[str] = []
    split_mismatch_sequence_ids: list[str] = []

    for sequence_id, parsed_row in sorted(parsed_by_id.items()):
        if not parsed_row.get('has_parsed_sequence'):
            continue
        gt_meta = gt_by_id.get(sequence_id)
        if gt_meta is None:
            missing_gt_sequence_ids.append(sequence_id)
            continue
        gt_memberships = sorted(gt_meta['split_memberships'])
        parsed_memberships = sorted(parsed_row.get('split_memberships', []))
        if gt_memberships != parsed_memberships:
            split_mismatch_sequence_ids.append(sequence_id)
            continue
        item = {
            'sequence_id': sequence_id,
            'sequence_name': gt_meta['sequence_name'],
            'camera_serial': gt_meta['camera_serial'],
            'object_name': gt_meta['object_name'],
            'gt_sequence_file': gt_meta['gt_sequence_file'],
            'parsed_sequence_file': parsed_row['parsed_sequence_file'],
            'split_memberships': gt_memberships,
        }
        items.append(item)
        for split_name in gt_memberships:
            split_rows[split_name].append(item)

    summary = {
        'kind': 'finetune',
        'generated_at_utc': datetime.now(timezone.utc).isoformat(),
        'unique_item_count': len(items),
        'split_row_counts': {k: len(v) for k, v in split_rows.items()},
        'missing_gt_sequence_count': len(missing_gt_sequence_ids),
        'missing_gt_sequence_ids': missing_gt_sequence_ids,
        'split_mismatch_sequence_count': len(split_mismatch_sequence_ids),
        'split_mismatch_sequence_ids': split_mismatch_sequence_ids,
        'items': items,
    }
    return summary, split_rows


def write_manifest_group(group_root: Path, summary: dict, split_rows: dict[str, list[dict[str, object]]]) -> None:
    group_root.mkdir(parents=True, exist_ok=True)
    (group_root / 'index.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    for split_name, rows in split_rows.items():
        (group_root / f'{split_name}.json').write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding='utf-8')


def main() -> None:
    ap = argparse.ArgumentParser(description='Build DexYCB PIOM training manifests for pretrain and fine-tune stages')
    ap.add_argument('--gt_split_index', default=str(DEFAULT_GT_SPLIT_INDEX))
    ap.add_argument('--parsed_split_index', default=str(DEFAULT_PARSED_SPLIT_INDEX))
    ap.add_argument('--perturbed_root', default=str(DEFAULT_PERTURBED_ROOT))
    ap.add_argument('--output_root', default=str(DEFAULT_OUTPUT_ROOT))
    args = ap.parse_args()

    gt_split_index_path = Path(args.gt_split_index).resolve()
    parsed_split_index_path = Path(args.parsed_split_index).resolve()
    perturbed_root = Path(args.perturbed_root).resolve()
    output_root = Path(args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    gt_index = load_json(gt_split_index_path)
    parsed_index = load_json(parsed_split_index_path)
    gt_by_id = build_gt_meta(gt_index)
    perturbed_map = scan_perturbed_files(perturbed_root)

    pretrain_summary, pretrain_splits = build_pretrain_manifest(gt_index, gt_by_id, perturbed_map)
    finetune_summary, finetune_splits = build_finetune_manifest(gt_index, parsed_index, gt_by_id)

    write_manifest_group(output_root / 'pretrain', pretrain_summary, pretrain_splits)
    write_manifest_group(output_root / 'finetune', finetune_summary, finetune_splits)

    top_index = {
        'generated_at_utc': datetime.now(timezone.utc).isoformat(),
        'output_root': str(output_root),
        'pretrain_index': str(output_root / 'pretrain' / 'index.json'),
        'finetune_index': str(output_root / 'finetune' / 'index.json'),
        'pretrain_unique_item_count': pretrain_summary['unique_item_count'],
        'finetune_unique_item_count': finetune_summary['unique_item_count'],
        'pretrain_split_row_counts': pretrain_summary['split_row_counts'],
        'finetune_split_row_counts': finetune_summary['split_row_counts'],
    }
    (output_root / 'index.json').write_text(json.dumps(top_index, indent=2, ensure_ascii=False), encoding='utf-8')
    print(output_root / 'index.json')
    print(json.dumps({
        'pretrain_unique_item_count': pretrain_summary['unique_item_count'],
        'finetune_unique_item_count': finetune_summary['unique_item_count'],
    }, ensure_ascii=False))


if __name__ == '__main__':
    main()
