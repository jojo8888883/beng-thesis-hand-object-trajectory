#!/usr/bin/env python3
from __future__ import annotations

import json
import tempfile
from pathlib import Path

from piom.eval.evaluate_piom import EvalConfig, run_eval
from piom.training.train_piom_two_stage import PIOMTwoStageConfig, run_two_stage_training


def main() -> None:
    baseline = run_eval(EvalConfig(
        stage='finetune',
        split_name='s0_val',
        device='auto',
        limit=1,
    ))
    with tempfile.TemporaryDirectory(prefix='piom_eval_smoke_') as tmp_dir:
        train_result = run_two_stage_training(PIOMTwoStageConfig(
            pretrain_split_name='s0_train',
            finetune_split_name='s0_train',
            batch_size=2,
            pretrain_steps=1,
            finetune_steps=1,
            pretrain_learning_rate=1e-4,
            pretrain_weight_decay=1e-4,
            finetune_learning_rate=5e-5,
            finetune_weight_decay=1e-4,
            device='auto',
            shuffle=False,
            output_root=tmp_dir,
            run_name='eval_smoke',
        ))
        ckpt = Path(train_result['run_dir']) / 'finetune_last.pt'
        checkpoint_eval = run_eval(EvalConfig(
            stage='finetune',
            split_name='s0_val',
            device='auto',
            checkpoint=str(ckpt),
            limit=1,
        ))
    print(json.dumps({
        'baseline_aggregate': baseline['aggregate'],
        'checkpoint_aggregate': checkpoint_eval['aggregate'],
    }, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
