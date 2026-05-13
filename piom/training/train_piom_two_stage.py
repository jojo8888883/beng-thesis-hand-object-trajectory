#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from piom.data.dexycb_training_dataset import DEFAULT_MANIFEST_ROOT
from piom.eval.evaluate_piom import EvalConfig, run_eval
from piom.losses.piom_losses import PIOMLoss, PIOMLossWeights
from piom.models.piom_model import PIOMModel, PIOMModelConfig
from piom.training.train_piom import (
    DistributedContext,
    PIOMPaperAugmentationConfig,
    PIOMTrainConfig,
    cleanup_distributed,
    create_optimizer,
    init_distributed_context,
    is_main_process,
    run_training_steps,
    summarize_benchmark_step_metrics,
    unwrap_model,
    validate_step_epoch_contract,
)


DEFAULT_RUN_ROOT = Path('./_DATA/paper_repro/dexycb/derived/piom_training_runs')


@dataclass
class PIOMTwoStageConfig:
    pretrain_split_name: str
    finetune_split_name: str
    manifest_root: str | Path = DEFAULT_MANIFEST_ROOT
    batch_size: int = 16
    pretrain_steps: int = 0
    finetune_steps: int = 0
    pretrain_epochs: int = 0
    finetune_epochs: int = 0
    pretrain_learning_rate: float = 1e-4
    pretrain_weight_decay: float = 0.0
    pretrain_lambda_object_pc: float = 1.0
    pretrain_lambda_joint_angle: float = 1.0
    finetune_learning_rate: float = 5e-5
    finetune_weight_decay: float = 0.0
    finetune_lambda_object_pc: float = 1.0
    finetune_lambda_joint_angle: float = 1.0
    enable_paper_augmentation: bool = True
    disable_rotation_so3: bool = False
    translation_noise_std: float = 0.2
    temporal_resample_min_scale: float = 0.7
    temporal_resample_max_scale: float = 1.3
    enable_synchronized_scaling: bool = False
    synchronized_scaling_min_scale: float = 1.0
    synchronized_scaling_max_scale: float = 1.0
    device: str = 'auto'
    shuffle: bool = False
    output_root: str | Path = DEFAULT_RUN_ROOT
    run_name: str = ''
    save_checkpoints: bool = True
    dataloader_num_workers: int = 4
    dataloader_pin_memory: bool = True
    dataloader_persistent_workers: bool = True
    dataloader_prefetch_factor: int = 4
    enable_tf32: bool = True
    mixed_precision: str = 'none'
    collect_debug_metrics: bool = False
    enable_benchmark_metrics: bool = False
    benchmark_warmup_steps: int = 10
    progress_write_interval: int = 100
    checkpoint_write_interval: int = 1000
    eval_split_name: str = ''
    eval_limit: int = 0
    finetune_init_checkpoint: str = ''


def serialize_config(config: PIOMTwoStageConfig, device: torch.device) -> dict[str, object]:
    payload = asdict(config)
    payload['manifest_root'] = str(config.manifest_root)
    payload['output_root'] = str(config.output_root)
    payload['resolved_device'] = str(device)
    return payload


def validate_two_stage_contract(config: PIOMTwoStageConfig) -> None:
    pretrain_requested = config.pretrain_steps > 0 or config.pretrain_epochs > 0
    finetune_requested = config.finetune_steps > 0 or config.finetune_epochs > 0

    if not pretrain_requested and not finetune_requested:
        raise ValueError('two-stage contract is empty: both pretrain and finetune are disabled')

    if pretrain_requested:
        validate_step_epoch_contract(config.pretrain_steps, config.pretrain_epochs, label='pretrain')
    elif not config.finetune_init_checkpoint:
        raise ValueError(
            'pretrain is disabled but finetune_init_checkpoint is empty; '
            'finetune-only resume requires an explicit checkpoint'
        )

    if finetune_requested:
        validate_step_epoch_contract(config.finetune_steps, config.finetune_epochs, label='finetune')


def make_run_dir(output_root: str | Path, run_name: str, ctx: DistributedContext) -> Path:
    root = Path(output_root).resolve()
    if is_main_process(ctx):
        root.mkdir(parents=True, exist_ok=True)
        final_name = run_name or datetime.now(timezone.utc).strftime('piom_two_stage_%Y%m%dT%H%M%SZ')
    else:
        final_name = ''
    if ctx.enabled:
        payload = [final_name]
        dist.broadcast_object_list(payload, src=0)
        final_name = payload[0]
    run_dir = root / final_name
    if is_main_process(ctx):
        if run_dir.exists():
            raise FileExistsError(f'run_dir already exists: {run_dir}')
        run_dir.mkdir(parents=True, exist_ok=False)
    if ctx.enabled:
        dist.barrier()
    return run_dir


def write_json(path: Path, payload: dict[str, object] | list[dict[str, object]]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')


def append_jsonl(path: Path, payload: dict[str, object]) -> None:
    with path.open('a', encoding='utf-8') as fh:
        fh.write(json.dumps(payload, ensure_ascii=False) + '\n')


def save_checkpoint(path: Path, stage: str, model: PIOMModel | DistributedDataParallel, config_payload: dict[str, object], step_metrics: list[dict[str, object]]) -> None:
    torch.save({
        'stage': stage,
        'config': config_payload,
        'step_metrics': step_metrics,
        'model_state_dict': unwrap_model(model).state_dict(),
    }, path)


def load_model_checkpoint(path: str | Path, model: PIOMModel | DistributedDataParallel, device: torch.device) -> None:
    payload = torch.load(Path(path), map_location=device)
    state_dict = payload.get('model_state_dict')
    if state_dict is None:
        raise RuntimeError(f'missing model_state_dict in checkpoint: {path}')
    unwrap_model(model).load_state_dict(state_dict)


def write_stage_progress(
    run_dir: Path,
    stage: str,
    step_idx: int,
    total_steps: int,
    metrics: dict[str, object],
) -> None:
    payload = {
        'stage': stage,
        'step': step_idx,
        'total_steps': total_steps,
        'metrics': metrics,
    }
    write_json(run_dir / f'{stage}_progress.json', payload)
    append_jsonl(run_dir / f'{stage}_progress.jsonl', payload)


def run_training_evals(config: PIOMTwoStageConfig, finetune_ckpt: Path | None, device: torch.device, ctx: DistributedContext) -> tuple[dict[str, object] | None, dict[str, object] | None]:
    if not is_main_process(ctx):
        return None, None
    if not config.eval_split_name:
        return None, None
    baseline = run_eval(EvalConfig(
        stage='finetune',
        split_name=config.eval_split_name,
        manifest_root=config.manifest_root,
        device=str(device),
        limit=config.eval_limit,
    ))
    checkpoint_eval = None
    if finetune_ckpt is not None:
        checkpoint_eval = run_eval(EvalConfig(
            stage='finetune',
            split_name=config.eval_split_name,
            manifest_root=config.manifest_root,
            device=str(device),
            checkpoint=str(finetune_ckpt),
            limit=config.eval_limit,
        ))
    return baseline, checkpoint_eval


def run_two_stage_training(config: PIOMTwoStageConfig) -> dict[str, object]:
    validate_two_stage_contract(config)
    ctx = init_distributed_context(config.device)
    device = ctx.device
    try:
        run_dir = make_run_dir(config.output_root, config.run_name, ctx)
        model: PIOMModel | DistributedDataParallel = PIOMModel(PIOMModelConfig()).to(device)
        if ctx.enabled:
            model = DistributedDataParallel(
                model,
                device_ids=None if device.type == 'cpu' else [ctx.local_rank],
                output_device=None if device.type == 'cpu' else ctx.local_rank,
            )
        pretrain_loss_fn = PIOMLoss(PIOMLossWeights(
            lambda_object_pc=config.pretrain_lambda_object_pc,
            lambda_joint_angle=config.pretrain_lambda_joint_angle,
        ))
        finetune_loss_fn = PIOMLoss(PIOMLossWeights(
            lambda_object_pc=config.finetune_lambda_object_pc,
            lambda_joint_angle=config.finetune_lambda_joint_angle,
        ))
        config_payload = serialize_config(config, device)
        config_payload['world_size'] = ctx.world_size

        def make_stage_callback(stage_name: str):
            def _callback(step_idx: int, total_steps: int, metrics: dict[str, object], model: PIOMModel | DistributedDataParallel) -> None:
                if not is_main_process(ctx):
                    return
                interval = max(int(config.progress_write_interval), 1)
                ckpt_interval = max(int(config.checkpoint_write_interval), 1)
                one_based_step = step_idx + 1
                if one_based_step % interval == 0 or one_based_step == total_steps:
                    write_stage_progress(run_dir, stage_name, one_based_step, total_steps, metrics)
                if config.save_checkpoints and (one_based_step % ckpt_interval == 0 or one_based_step == total_steps):
                    save_checkpoint(
                        run_dir / f'{stage_name}_latest.pt',
                        stage_name,
                        model,
                        config_payload,
                        [metrics],
                    )
            return _callback

        pretrain_config = PIOMTrainConfig(
            stage='pretrain',
            split_name=config.pretrain_split_name,
            manifest_root=config.manifest_root,
            batch_size=config.batch_size,
            learning_rate=config.pretrain_learning_rate,
            weight_decay=config.pretrain_weight_decay,
            lambda_object_pc=config.pretrain_lambda_object_pc,
            lambda_joint_angle=config.pretrain_lambda_joint_angle,
            num_steps=config.pretrain_steps,
            num_epochs=config.pretrain_epochs,
            shuffle=config.shuffle,
            device=str(device),
            dataloader_num_workers=config.dataloader_num_workers,
            dataloader_pin_memory=config.dataloader_pin_memory,
            dataloader_persistent_workers=config.dataloader_persistent_workers,
            dataloader_prefetch_factor=config.dataloader_prefetch_factor,
            enable_tf32=config.enable_tf32,
            mixed_precision=config.mixed_precision,
            collect_debug_metrics=config.collect_debug_metrics,
            enable_benchmark_metrics=config.enable_benchmark_metrics,
            benchmark_warmup_steps=config.benchmark_warmup_steps,
            enable_paper_augmentation=config.enable_paper_augmentation,
            paper_augmentation=PIOMPaperAugmentationConfig(
                rotation_so3=not config.disable_rotation_so3,
                translation_sigma_m=config.translation_noise_std,
                temporal_resample_min_scale=config.temporal_resample_min_scale,
                temporal_resample_max_scale=config.temporal_resample_max_scale,
                synchronized_scaling_enabled=config.enable_synchronized_scaling,
                synchronized_scaling_min_scale=config.synchronized_scaling_min_scale,
                synchronized_scaling_max_scale=config.synchronized_scaling_max_scale,
            ),
        )
        pretrain_requested = config.pretrain_steps > 0 or config.pretrain_epochs > 0
        if pretrain_requested:
            pretrain_optimizer = create_optimizer(model, config.pretrain_learning_rate, config.pretrain_weight_decay)
            pretrain_steps = run_training_steps(
                model,
                pretrain_loss_fn,
                pretrain_optimizer,
                pretrain_config,
                device=device,
                ctx=ctx,
                on_main_step=make_stage_callback('pretrain'),
            )
        else:
            pretrain_steps = []
            if config.finetune_init_checkpoint:
                load_model_checkpoint(config.finetune_init_checkpoint, model, device)
        if is_main_process(ctx):
            write_json(run_dir / 'pretrain_metrics.json', pretrain_steps)
            if config.save_checkpoints:
                save_checkpoint(run_dir / 'pretrain_last.pt', 'pretrain', model, config_payload, pretrain_steps)

        if ctx.enabled:
            dist.barrier()

        finetune_config = PIOMTrainConfig(
            stage='finetune',
            split_name=config.finetune_split_name,
            manifest_root=config.manifest_root,
            batch_size=config.batch_size,
            learning_rate=config.finetune_learning_rate,
            weight_decay=config.finetune_weight_decay,
            lambda_object_pc=config.finetune_lambda_object_pc,
            lambda_joint_angle=config.finetune_lambda_joint_angle,
            num_steps=config.finetune_steps,
            num_epochs=config.finetune_epochs,
            shuffle=config.shuffle,
            device=str(device),
            dataloader_num_workers=config.dataloader_num_workers,
            dataloader_pin_memory=config.dataloader_pin_memory,
            dataloader_persistent_workers=config.dataloader_persistent_workers,
            dataloader_prefetch_factor=config.dataloader_prefetch_factor,
            enable_tf32=config.enable_tf32,
            mixed_precision=config.mixed_precision,
            collect_debug_metrics=config.collect_debug_metrics,
            enable_benchmark_metrics=config.enable_benchmark_metrics,
            benchmark_warmup_steps=config.benchmark_warmup_steps,
            enable_paper_augmentation=config.enable_paper_augmentation,
            paper_augmentation=PIOMPaperAugmentationConfig(
                rotation_so3=not config.disable_rotation_so3,
                translation_sigma_m=config.translation_noise_std,
                temporal_resample_min_scale=config.temporal_resample_min_scale,
                temporal_resample_max_scale=config.temporal_resample_max_scale,
                synchronized_scaling_enabled=config.enable_synchronized_scaling,
                synchronized_scaling_min_scale=config.synchronized_scaling_min_scale,
                synchronized_scaling_max_scale=config.synchronized_scaling_max_scale,
            ),
        )
        finetune_requested = config.finetune_steps > 0 or config.finetune_epochs > 0
        if finetune_requested:
            finetune_optimizer = create_optimizer(model, config.finetune_learning_rate, config.finetune_weight_decay)
            finetune_steps = run_training_steps(
                model,
                finetune_loss_fn,
                finetune_optimizer,
                finetune_config,
                device=device,
                ctx=ctx,
                on_main_step=make_stage_callback('finetune'),
            )
        else:
            finetune_steps = []
        finetune_ckpt = None
        if is_main_process(ctx):
            write_json(run_dir / 'finetune_metrics.json', finetune_steps)
            if config.save_checkpoints:
                finetune_ckpt = run_dir / 'finetune_last.pt'
                save_checkpoint(finetune_ckpt, 'finetune', model, config_payload, finetune_steps)

        if ctx.enabled:
            dist.barrier()

        baseline_eval, checkpoint_eval = run_training_evals(config, finetune_ckpt, device, ctx)
        if is_main_process(ctx):
            if baseline_eval is not None:
                write_json(run_dir / 'eval_baseline.json', baseline_eval)
            if checkpoint_eval is not None:
                write_json(run_dir / 'eval_finetune.json', checkpoint_eval)

            summary = {
                'config': config_payload,
                'run_dir': str(run_dir),
                'pretrain_steps': pretrain_steps,
                'finetune_steps': finetune_steps,
                'eval_baseline_aggregate': None if baseline_eval is None else baseline_eval['aggregate'],
                'eval_finetune_aggregate': None if checkpoint_eval is None else checkpoint_eval['aggregate'],
            }
            pretrain_benchmark_summary = summarize_benchmark_step_metrics(pretrain_steps, config.benchmark_warmup_steps)
            finetune_benchmark_summary = summarize_benchmark_step_metrics(finetune_steps, config.benchmark_warmup_steps)
            if pretrain_benchmark_summary is not None:
                summary['pretrain_benchmark_summary'] = pretrain_benchmark_summary
            if finetune_benchmark_summary is not None:
                summary['finetune_benchmark_summary'] = finetune_benchmark_summary
            write_json(run_dir / 'summary.json', summary)
            write_json(run_dir / 'config.json', config_payload)
        else:
            summary = {
                'config': config_payload,
                'run_dir': str(run_dir),
                'pretrain_steps': [],
                'finetune_steps': [],
                'eval_baseline_aggregate': None,
                'eval_finetune_aggregate': None,
            }
        if ctx.enabled:
            dist.barrier()
        return summary
    finally:
        cleanup_distributed(ctx)


def main() -> None:
    ap = argparse.ArgumentParser(description='Run the first two-stage PIOM training driver on DexYCB manifests')
    ap.add_argument('--pretrain_split_name', default='s0_train')
    ap.add_argument('--finetune_split_name', default='s0_train')
    ap.add_argument('--manifest_root', default=str(DEFAULT_MANIFEST_ROOT))
    ap.add_argument('--batch_size', type=int, default=16)
    ap.add_argument('--pretrain_steps', type=int, default=0)
    ap.add_argument('--finetune_steps', type=int, default=0)
    ap.add_argument('--pretrain_epochs', type=int, default=0)
    ap.add_argument('--finetune_epochs', type=int, default=0)
    ap.add_argument('--pretrain_learning_rate', type=float, default=1e-4)
    ap.add_argument('--pretrain_weight_decay', type=float, default=0.0)
    ap.add_argument('--pretrain_lambda_object_pc', type=float, default=1.0)
    ap.add_argument('--pretrain_lambda_joint_angle', type=float, default=1.0)
    ap.add_argument('--finetune_learning_rate', type=float, default=5e-5)
    ap.add_argument('--finetune_weight_decay', type=float, default=0.0)
    ap.add_argument('--finetune_lambda_object_pc', type=float, default=1.0)
    ap.add_argument('--finetune_lambda_joint_angle', type=float, default=1.0)
    ap.add_argument('--disable_paper_augmentation', action='store_true')
    ap.add_argument('--disable_rotation_so3', action='store_true')
    ap.add_argument('--translation_noise_std', type=float, default=0.2)
    ap.add_argument('--temporal_resample_min_scale', type=float, default=0.7)
    ap.add_argument('--temporal_resample_max_scale', type=float, default=1.3)
    ap.add_argument('--enable_synchronized_scaling', action='store_true')
    ap.add_argument('--synchronized_scaling_min_scale', type=float, default=1.0)
    ap.add_argument('--synchronized_scaling_max_scale', type=float, default=1.0)
    ap.add_argument('--device', default='auto')
    ap.add_argument('--shuffle', action='store_true')
    ap.add_argument('--output_root', default=str(DEFAULT_RUN_ROOT))
    ap.add_argument('--run_name', default='')
    ap.add_argument('--no_save_checkpoints', action='store_true')
    ap.add_argument('--dataloader_num_workers', type=int, default=4)
    ap.add_argument('--disable_dataloader_pin_memory', action='store_true')
    ap.add_argument('--disable_dataloader_persistent_workers', action='store_true')
    ap.add_argument('--dataloader_prefetch_factor', type=int, default=4)
    ap.add_argument('--mixed_precision', choices=('none', 'bf16', 'fp16'), default='none')
    ap.add_argument('--disable_tf32', action='store_true')
    ap.add_argument('--collect_debug_metrics', action='store_true')
    ap.add_argument('--enable_benchmark_metrics', action='store_true')
    ap.add_argument('--benchmark_warmup_steps', type=int, default=10)
    ap.add_argument('--progress_write_interval', type=int, default=100)
    ap.add_argument('--checkpoint_write_interval', type=int, default=1000)
    ap.add_argument('--eval_split_name', default='')
    ap.add_argument('--eval_limit', type=int, default=0)
    ap.add_argument('--finetune_init_checkpoint', default='')
    args = ap.parse_args()

    config = PIOMTwoStageConfig(
        pretrain_split_name=args.pretrain_split_name,
        finetune_split_name=args.finetune_split_name,
        manifest_root=args.manifest_root,
        batch_size=args.batch_size,
        pretrain_steps=args.pretrain_steps,
        finetune_steps=args.finetune_steps,
        pretrain_epochs=args.pretrain_epochs,
        finetune_epochs=args.finetune_epochs,
        pretrain_learning_rate=args.pretrain_learning_rate,
        pretrain_weight_decay=args.pretrain_weight_decay,
        pretrain_lambda_object_pc=args.pretrain_lambda_object_pc,
        pretrain_lambda_joint_angle=args.pretrain_lambda_joint_angle,
        finetune_learning_rate=args.finetune_learning_rate,
        finetune_weight_decay=args.finetune_weight_decay,
        finetune_lambda_object_pc=args.finetune_lambda_object_pc,
        finetune_lambda_joint_angle=args.finetune_lambda_joint_angle,
        enable_paper_augmentation=not args.disable_paper_augmentation,
        disable_rotation_so3=args.disable_rotation_so3,
        translation_noise_std=args.translation_noise_std,
        temporal_resample_min_scale=args.temporal_resample_min_scale,
        temporal_resample_max_scale=args.temporal_resample_max_scale,
        enable_synchronized_scaling=args.enable_synchronized_scaling,
        synchronized_scaling_min_scale=args.synchronized_scaling_min_scale,
        synchronized_scaling_max_scale=args.synchronized_scaling_max_scale,
        device=args.device,
        shuffle=args.shuffle,
        output_root=args.output_root,
        run_name=args.run_name,
        save_checkpoints=not args.no_save_checkpoints,
        dataloader_num_workers=args.dataloader_num_workers,
        dataloader_pin_memory=not args.disable_dataloader_pin_memory,
        dataloader_persistent_workers=not args.disable_dataloader_persistent_workers,
        dataloader_prefetch_factor=args.dataloader_prefetch_factor,
        enable_tf32=not args.disable_tf32,
        mixed_precision=args.mixed_precision,
        collect_debug_metrics=args.collect_debug_metrics,
        enable_benchmark_metrics=args.enable_benchmark_metrics,
        benchmark_warmup_steps=args.benchmark_warmup_steps,
        progress_write_interval=args.progress_write_interval,
        checkpoint_write_interval=args.checkpoint_write_interval,
        eval_split_name=args.eval_split_name,
        eval_limit=args.eval_limit,
        finetune_init_checkpoint=args.finetune_init_checkpoint,
    )
    validate_two_stage_contract(config)
    result = run_two_stage_training(config)
    rank = int(os.environ.get('RANK', '0'))
    if rank == 0:
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
