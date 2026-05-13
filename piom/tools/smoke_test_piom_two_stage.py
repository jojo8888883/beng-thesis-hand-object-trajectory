#!/usr/bin/env python3
from __future__ import annotations

import json
import tempfile
from pathlib import Path

from piom.training.train_piom_two_stage import PIOMTwoStageConfig, run_two_stage_training


REQUIRED_ARTIFACTS = (
    "config.json",
    "summary.json",
    "pretrain_metrics.json",
    "finetune_metrics.json",
    "pretrain_last.pt",
    "finetune_last.pt",
    "eval_baseline.json",
    "eval_finetune.json",
)


def run_case(*, name: str, pretrain_steps: int, finetune_steps: int, expect_pretrain_len: int) -> dict[str, object]:
    with tempfile.TemporaryDirectory(prefix=f"piom_two_stage_smoke_{name}_") as tmp_dir:
        result = run_two_stage_training(PIOMTwoStageConfig(
            pretrain_split_name="s0_train",
            finetune_split_name="s0_train",
            batch_size=2,
            pretrain_steps=pretrain_steps,
            finetune_steps=finetune_steps,
            pretrain_epochs=0,
            finetune_epochs=0,
            pretrain_learning_rate=1e-4,
            pretrain_weight_decay=0.0,
            finetune_learning_rate=5e-5,
            finetune_weight_decay=0.0,
            device="cpu",
            shuffle=False,
            output_root=tmp_dir,
            run_name=name,
            eval_split_name="s0_val",
            eval_limit=1,
        ))
        run_dir = Path(result["run_dir"])
        missing = [artifact for artifact in REQUIRED_ARTIFACTS if not (run_dir / artifact).exists()]
        if missing:
            raise RuntimeError(f"{name}: missing training artifacts: {missing}")
        if len(result["pretrain_steps"]) != expect_pretrain_len:
            raise RuntimeError(f"{name}: unexpected pretrain metric len {len(result['pretrain_steps'])}, expected {expect_pretrain_len}")
        if len(result["finetune_steps"]) != finetune_steps:
            raise RuntimeError(f"{name}: unexpected finetune metric len {len(result['finetune_steps'])}, expected {finetune_steps}")
        return {
            "run_dir": str(run_dir),
            "artifacts": sorted(REQUIRED_ARTIFACTS),
            "eval_baseline_aggregate": result["eval_baseline_aggregate"],
            "eval_finetune_aggregate": result["eval_finetune_aggregate"],
            "result": result,
        }


def main() -> None:
    payload = {
        "standard_two_stage": run_case(name="smoke", pretrain_steps=1, finetune_steps=1, expect_pretrain_len=1),
        "finetune_only": run_case(name="smoke_finetune_only", pretrain_steps=0, finetune_steps=1, expect_pretrain_len=0),
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
