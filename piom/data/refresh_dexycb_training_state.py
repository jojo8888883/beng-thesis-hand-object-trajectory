#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

REPO_ROOT = Path('.')
PYTHON = 'python'
PARSED_SEQUENCES = REPO_ROOT / 'piom/data/build_dexycb_parsed_sequences.py'
PARSED_SPLIT_INDEX = REPO_ROOT / 'piom/data/build_dexycb_parsed_split_index.py'
TRAINING_MANIFESTS = REPO_ROOT / 'piom/data/build_dexycb_training_manifests.py'


def run_step(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True)


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding='utf-8'))


def main() -> None:
    ap = argparse.ArgumentParser(description='Refresh DexYCB PIOM training state in the only valid order: parsed sequences -> parsed split index -> training manifests')
    ap.add_argument('--skip_existing', action='store_true', help='Forward --skip_existing to parsed sequence builder')
    args = ap.parse_args()

    parsed_sequence_cmd = [PYTHON, str(PARSED_SEQUENCES)]
    if args.skip_existing:
        parsed_sequence_cmd.append('--skip_existing')
    run_step(parsed_sequence_cmd)
    run_step([PYTHON, str(PARSED_SPLIT_INDEX)])
    run_step([PYTHON, str(TRAINING_MANIFESTS)])

    parsed_index = load_json(REPO_ROOT / '_DATA/paper_repro/dexycb/derived/piom_training_data/parsed_splits/official_parsed_split_index.json')
    manifests_index = load_json(REPO_ROOT / '_DATA/paper_repro/dexycb/derived/piom_training_data/manifests/index.json')

    summary = {
        'parsed_package_count': parsed_index['package_count'],
        'parsed_split_counts': parsed_index['split_counts'],
        'pretrain_unique_item_count': manifests_index['pretrain_unique_item_count'],
        'finetune_unique_item_count': manifests_index['finetune_unique_item_count'],
    }
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == '__main__':
    main()
