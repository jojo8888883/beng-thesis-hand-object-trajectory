#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

REPO_ROOT = Path('.')
PYTHON = 'python'

GT_SEQUENCES = REPO_ROOT / 'piom/data/build_dexycb_gt_sequences.py'
GT_SPLIT_INDEX = REPO_ROOT / 'piom/data/build_dexycb_split_index.py'
PARSED_SEQUENCES = REPO_ROOT / 'piom/data/build_dexycb_parsed_sequences.py'
PARSED_SPLIT_INDEX = REPO_ROOT / 'piom/data/build_dexycb_parsed_split_index.py'
PERTURBED_SEQUENCES = REPO_ROOT / 'piom/data/build_dexycb_perturbed_sequences.py'
TRAINING_MANIFESTS = REPO_ROOT / 'piom/data/build_dexycb_training_manifests.py'

DEFAULT_GT_OUTPUT_ROOT = REPO_ROOT / '_DATA/paper_repro/dexycb/derived/piom_training_data/gt_sequences_manoaligned_v1_20260415'
DEFAULT_GT_SPLIT_OUTPUT_ROOT = REPO_ROOT / '_DATA/paper_repro/dexycb/derived/piom_training_data/splits_manoaligned_v1_20260415'
DEFAULT_PARSED_OUTPUT_ROOT = REPO_ROOT / '_DATA/paper_repro/dexycb/derived/piom_training_data/parsed_sequences_manoaligned_v1_20260415'
DEFAULT_PARSED_SPLIT_OUTPUT_ROOT = REPO_ROOT / '_DATA/paper_repro/dexycb/derived/piom_training_data/parsed_splits_manoaligned_v1_20260415'
DEFAULT_PERTURBED_OUTPUT_ROOT = REPO_ROOT / '_DATA/paper_repro/dexycb/derived/piom_training_data/perturbed_sequences_manoaligned_v1_20260415'
DEFAULT_MANIFEST_OUTPUT_ROOT = REPO_ROOT / '_DATA/paper_repro/dexycb/derived/piom_training_data/manifests_manoaligned_v1_20260415'


def run_step(cmd: list[str]) -> None:
    env = os.environ.copy()
    existing = env.get('PYTHONPATH', '')
    env['PYTHONPATH'] = f'{REPO_ROOT}:{existing}' if existing else str(REPO_ROOT)
    subprocess.run(cmd, check=True, env=env)


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding='utf-8'))


def main() -> None:
    ap = argparse.ArgumentParser(
        description='Refresh DexYCB PIOM training state with MANO-reconstructed hand semantics.'
    )
    ap.add_argument('--gt_output_root', default=str(DEFAULT_GT_OUTPUT_ROOT))
    ap.add_argument('--gt_split_output_root', default=str(DEFAULT_GT_SPLIT_OUTPUT_ROOT))
    ap.add_argument('--parsed_output_root', default=str(DEFAULT_PARSED_OUTPUT_ROOT))
    ap.add_argument('--parsed_split_output_root', default=str(DEFAULT_PARSED_SPLIT_OUTPUT_ROOT))
    ap.add_argument('--perturbed_output_root', default=str(DEFAULT_PERTURBED_OUTPUT_ROOT))
    ap.add_argument('--manifest_output_root', default=str(DEFAULT_MANIFEST_OUTPUT_ROOT))
    ap.add_argument('--skip_existing', action='store_true')
    ap.add_argument('--perturbation_preset', default='pinned_v1')
    args = ap.parse_args()

    gt_output_root = Path(args.gt_output_root).resolve()
    gt_split_output_root = Path(args.gt_split_output_root).resolve()
    parsed_output_root = Path(args.parsed_output_root).resolve()
    parsed_split_output_root = Path(args.parsed_split_output_root).resolve()
    perturbed_output_root = Path(args.perturbed_output_root).resolve()
    manifest_output_root = Path(args.manifest_output_root).resolve()

    gt_cmd = [
        PYTHON,
        str(GT_SEQUENCES),
        '--output_root',
        str(gt_output_root),
        '--hand_semantics',
        'mano_reconstructed',
    ]
    parsed_cmd = [
        PYTHON,
        str(PARSED_SEQUENCES),
        '--output_root',
        str(parsed_output_root),
        '--hand_semantics',
        'mano_reconstructed',
    ]
    perturbed_cmd = [
        PYTHON,
        str(PERTURBED_SEQUENCES),
        '--gt_root',
        str(gt_output_root),
        '--split_index',
        str(gt_split_output_root / 'official_split_index.json'),
        '--output_root',
        str(perturbed_output_root),
        '--split_name',
        'all',
        '--preset',
        args.perturbation_preset,
    ]
    if args.skip_existing:
        gt_cmd.append('--skip_existing')
        parsed_cmd.append('--skip_existing')
        perturbed_cmd.append('--skip_existing')

    run_step(gt_cmd)
    run_step([
        PYTHON,
        str(GT_SPLIT_INDEX),
        '--gt_root',
        str(gt_output_root),
        '--output_root',
        str(gt_split_output_root),
    ])
    run_step(parsed_cmd)
    run_step([
        PYTHON,
        str(PARSED_SPLIT_INDEX),
        '--parsed_root',
        str(parsed_output_root),
        '--output_root',
        str(parsed_split_output_root),
    ])
    run_step(perturbed_cmd)
    run_step([
        PYTHON,
        str(TRAINING_MANIFESTS),
        '--gt_split_index',
        str(gt_split_output_root / 'official_split_index.json'),
        '--parsed_split_index',
        str(parsed_split_output_root / 'official_parsed_split_index.json'),
        '--perturbed_root',
        str(perturbed_output_root),
        '--output_root',
        str(manifest_output_root),
    ])

    gt_index = load_json(gt_split_output_root / 'official_split_index.json')
    parsed_index = load_json(parsed_split_output_root / 'official_parsed_split_index.json')
    manifests_index = load_json(manifest_output_root / 'index.json')
    summary = {
        'gt_output_root': str(gt_output_root),
        'parsed_output_root': str(parsed_output_root),
        'perturbed_output_root': str(perturbed_output_root),
        'manifest_output_root': str(manifest_output_root),
        'gt_package_count': gt_index['package_count'],
        'parsed_package_count': parsed_index['package_count'],
        'pretrain_unique_item_count': manifests_index['pretrain_unique_item_count'],
        'finetune_unique_item_count': manifests_index['finetune_unique_item_count'],
    }
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == '__main__':
    main()
