#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

DEFAULT_RUN_ROOT = Path("./_DATA/paper_repro/dexycb/derived/piom_training_runs")
METRIC_KEYS = (
    "mean_mpjpe_mm",
    "mean_adds_mm",
    "mean_fd_hand_mm",
    "mean_fd_object_mm",
    "mean_jk_hand_mm",
    "mean_jk_object_mm",
)


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def compute_delta(baseline: dict | None, finetune: dict | None) -> dict[str, float] | None:
    if not baseline or not finetune:
        return None
    out: dict[str, float] = {}
    for key in METRIC_KEYS:
        if key in baseline and key in finetune:
            out[key] = float(finetune[key]) - float(baseline[key])
    return out


def summarize_run(run_dir: Path) -> dict[str, object]:
    summary_path = run_dir / "summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"missing summary.json: {run_dir}")
    summary = load_json(summary_path)
    config = summary.get("config", {})
    run = {
        "run_name": run_dir.name,
        "run_dir": str(run_dir),
        "config": {
            "pretrain_split_name": config.get("pretrain_split_name"),
            "finetune_split_name": config.get("finetune_split_name"),
            "batch_size": config.get("batch_size"),
            "pretrain_steps": config.get("pretrain_steps"),
            "finetune_steps": config.get("finetune_steps"),
            "pretrain_learning_rate": config.get("pretrain_learning_rate"),
            "pretrain_weight_decay": config.get("pretrain_weight_decay"),
            "finetune_learning_rate": config.get("finetune_learning_rate"),
            "finetune_weight_decay": config.get("finetune_weight_decay"),
            "resolved_device": config.get("resolved_device"),
        },
        "summary_eval": {
            "baseline": summary.get("eval_baseline_aggregate"),
            "finetune": summary.get("eval_finetune_aggregate"),
            "delta": compute_delta(summary.get("eval_baseline_aggregate"), summary.get("eval_finetune_aggregate")),
        },
        "extra_full_evals": {},
    }
    for base_file in sorted(run_dir.glob("eval_baseline_*_full.json")):
        split = base_file.name[len("eval_baseline_"):-len("_full.json")]
        fin_file = run_dir / f"eval_finetune_{split}_full.json"
        baseline = load_json(base_file).get("aggregate")
        finetune = load_json(fin_file).get("aggregate") if fin_file.exists() else None
        run["extra_full_evals"][split] = {
            "baseline": baseline,
            "finetune": finetune,
            "delta": compute_delta(baseline, finetune),
        }
    for fin_file in sorted(run_dir.glob("eval_finetune_*_full.json")):
        split = fin_file.name[len("eval_finetune_"):-len("_full.json")]
        run["extra_full_evals"].setdefault(split, {
            "baseline": None,
            "finetune": load_json(fin_file).get("aggregate"),
            "delta": None,
        })
    return run


def iter_run_dirs(run_root: Path, contains: str) -> list[Path]:
    runs = []
    for child in sorted(run_root.iterdir()):
        if not child.is_dir():
            continue
        if contains and contains not in child.name:
            continue
        if (child / "summary.json").exists():
            runs.append(child)
    return runs


def main() -> None:
    ap = argparse.ArgumentParser(description="Summarize PIOM training runs from saved summary/eval artifacts")
    ap.add_argument("--run_root", default=str(DEFAULT_RUN_ROOT))
    ap.add_argument("--contains", default="")
    args = ap.parse_args()

    run_root = Path(args.run_root).resolve()
    runs = [summarize_run(path) for path in iter_run_dirs(run_root, args.contains)]
    print(json.dumps({
        "run_root": str(run_root),
        "contains": args.contains,
        "num_runs": len(runs),
        "runs": runs,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
