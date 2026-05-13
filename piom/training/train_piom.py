#!/usr/bin/env python3
from __future__ import annotations

import argparse
import contextlib
import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
import torch.distributed as dist
from pytorch3d.transforms import axis_angle_to_matrix, matrix_to_axis_angle
from torch.nn.parallel import DistributedDataParallel
from torch.optim import Adam
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from piom.data.dexycb_training_dataset import DEFAULT_MANIFEST_ROOT, DexYCBPIOMDataset, collate_piom_batch
from piom.losses.piom_losses import PIOMLoss, PIOMLossWeights
from piom.models.piom_model import PIOMModel, PIOMModelConfig


@dataclass
class PIOMPaperAugmentationConfig:
    rotation_so3: bool = True
    translation_sigma_m: float = 0.2
    temporal_resample_min_scale: float = 0.7
    temporal_resample_max_scale: float = 1.3
    max_seq_len: int = 120
    synchronized_scaling_enabled: bool = False
    synchronized_scaling_min_scale: float = 1.0
    synchronized_scaling_max_scale: float = 1.0


@dataclass
class PIOMTrainConfig:
    stage: str
    split_name: str
    manifest_root: str | Path = DEFAULT_MANIFEST_ROOT
    batch_size: int = 16
    learning_rate: float = 1e-4
    weight_decay: float = 0.0
    lambda_object_pc: float = 1.0
    lambda_joint_angle: float = 1.0
    num_steps: int = 0
    num_epochs: int = 0
    shuffle: bool = True
    device: str = 'auto'
    dataloader_num_workers: int = 4
    dataloader_pin_memory: bool = True
    dataloader_persistent_workers: bool = True
    dataloader_prefetch_factor: int = 4
    enable_tf32: bool = True
    mixed_precision: str = 'none'
    collect_debug_metrics: bool = False
    enable_benchmark_metrics: bool = False
    benchmark_warmup_steps: int = 10
    enable_paper_augmentation: bool = True
    paper_augmentation: PIOMPaperAugmentationConfig = field(default_factory=PIOMPaperAugmentationConfig)


@dataclass
class DistributedContext:
    enabled: bool
    rank: int
    world_size: int
    local_rank: int
    device: torch.device
    backend: str | None = None


def resolve_device(device: str) -> torch.device:
    if device == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return torch.device(device)


def init_distributed_context(device: str) -> DistributedContext:
    world_size = int(os.environ.get('WORLD_SIZE', '1'))
    rank = int(os.environ.get('RANK', '0'))
    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    if world_size <= 1:
        return DistributedContext(
            enabled=False,
            rank=0,
            world_size=1,
            local_rank=0,
            device=resolve_device(device),
            backend=None,
        )

    requested_device = resolve_device(device)
    if requested_device.type == 'cpu':
        backend = 'gloo'
        resolved_device = torch.device('cpu')
    else:
        if not torch.cuda.is_available():
            raise RuntimeError('distributed PIOM training requested without CUDA availability')
        backend = 'nccl'
        resolved_device = torch.device(f'cuda:{local_rank}')
        torch.cuda.set_device(local_rank)

    if not dist.is_initialized():
        dist.init_process_group(backend=backend)

    return DistributedContext(
        enabled=True,
        rank=rank,
        world_size=world_size,
        local_rank=local_rank,
        device=resolved_device,
        backend=backend,
    )


def cleanup_distributed(ctx: DistributedContext) -> None:
    if ctx.enabled and dist.is_initialized():
        dist.destroy_process_group()


def is_main_process(ctx: DistributedContext) -> bool:
    return ctx.rank == 0


def unwrap_model(model: PIOMModel | DistributedDataParallel) -> PIOMModel:
    if isinstance(model, DistributedDataParallel):
        return model.module
    return model


def validate_step_epoch_contract(num_steps: int, num_epochs: int, *, label: str) -> None:
    if num_steps > 0 and num_epochs > 0:
        raise ValueError(
            f'{label} contract is ambiguous: num_steps={num_steps} and num_epochs={num_epochs}. '
            'Set one of them to 0.'
        )
    if num_steps <= 0 and num_epochs <= 0:
        raise ValueError(
            f'{label} contract is empty: num_steps={num_steps} and num_epochs={num_epochs}. '
            'Set one of them to a positive value.'
        )


def average_scalar_across_ranks(value: float, ctx: DistributedContext, device: torch.device) -> float:
    if not ctx.enabled:
        return float(value)
    tensor = torch.tensor(float(value), dtype=torch.float32, device=device)
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    tensor /= float(ctx.world_size)
    return float(tensor.item())


def sum_int_across_ranks(value: int, ctx: DistributedContext, device: torch.device) -> int:
    if not ctx.enabled:
        return int(value)
    tensor = torch.tensor(int(value), dtype=torch.int64, device=device)
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return int(tensor.item())


def create_optimizer(model: PIOMModel, learning_rate: float, weight_decay: float) -> Adam:
    return Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)


def validate_mixed_precision(mode: str) -> None:
    if mode not in {'none', 'bf16', 'fp16'}:
        raise ValueError(f'unsupported mixed_precision mode: {mode}')


def configure_cuda_runtime(config: PIOMTrainConfig, ctx: DistributedContext) -> None:
    if ctx.device.type != 'cuda':
        return
    torch.backends.cuda.matmul.allow_tf32 = bool(config.enable_tf32)
    torch.backends.cudnn.allow_tf32 = bool(config.enable_tf32)


def create_grad_scaler(config: PIOMTrainConfig, ctx: DistributedContext):
    enabled = ctx.device.type == 'cuda' and config.mixed_precision == 'fp16'
    return torch.cuda.amp.GradScaler(enabled=enabled)


def make_autocast_context(config: PIOMTrainConfig, device: torch.device):
    if device.type != 'cuda' or config.mixed_precision == 'none':
        return contextlib.nullcontext()
    dtype = torch.bfloat16 if config.mixed_precision == 'bf16' else torch.float16
    return torch.autocast(device_type='cuda', dtype=dtype)


def average_tensor_across_ranks(tensor: torch.Tensor, ctx: DistributedContext) -> torch.Tensor:
    if not ctx.enabled:
        return tensor
    reduced = tensor.clone()
    dist.all_reduce(reduced, op=dist.ReduceOp.SUM)
    reduced /= float(ctx.world_size)
    return reduced


def _move_value_to_device(value, device: torch.device):
    if isinstance(value, torch.Tensor):
        return value.to(device, non_blocking=device.type == 'cuda')
    if isinstance(value, list):
        if value and isinstance(value[0], torch.Tensor):
            return [item.to(device, non_blocking=device.type == 'cuda') for item in value]
        return value
    return value


def move_batch_to_device(batch: dict[str, object], device: torch.device) -> dict[str, object]:
    return {key: _move_value_to_device(value, device) for key, value in batch.items()}


def create_training_state(config: PIOMTrainConfig) -> tuple[PIOMModel | DistributedDataParallel, PIOMLoss, Adam, DistributedContext]:
    validate_mixed_precision(config.mixed_precision)
    ctx = init_distributed_context(config.device)
    configure_cuda_runtime(config, ctx)
    model = PIOMModel(PIOMModelConfig()).to(ctx.device)
    if ctx.enabled:
        model = DistributedDataParallel(
            model,
            device_ids=None if ctx.device.type == 'cpu' else [ctx.local_rank],
            output_device=None if ctx.device.type == 'cpu' else ctx.local_rank,
        )
    loss_fn = PIOMLoss(PIOMLossWeights(
        lambda_object_pc=config.lambda_object_pc,
        lambda_joint_angle=config.lambda_joint_angle,
    ))
    optimizer = create_optimizer(model, config.learning_rate, config.weight_decay)
    return model, loss_fn, optimizer, ctx


def _to_tensor_local(value) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value
    return torch.as_tensor(value)


def _sample_uniform_so3(dtype: torch.dtype = torch.float32) -> torch.Tensor:
    u1, u2, u3 = torch.rand(3, dtype=dtype)
    q = torch.stack([
        torch.sqrt(1.0 - u1) * torch.sin(2.0 * torch.pi * u2),
        torch.sqrt(1.0 - u1) * torch.cos(2.0 * torch.pi * u2),
        torch.sqrt(u1) * torch.sin(2.0 * torch.pi * u3),
        torch.sqrt(u1) * torch.cos(2.0 * torch.pi * u3),
    ], dim=0)
    x, y, z, w = q
    rot = torch.stack([
        torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)]),
        torch.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)]),
        torch.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]),
    ], dim=0)
    return rot


def _linear_resample_sequence(seq: torch.Tensor, sample_pos: torch.Tensor) -> torch.Tensor:
    length = int(seq.shape[0])
    if length == 1:
        return seq.repeat(sample_pos.shape[0], *([1] * (seq.ndim - 1)))
    left = torch.floor(sample_pos).long().clamp(0, length - 1)
    right = torch.ceil(sample_pos).long().clamp(0, length - 1)
    weight = (sample_pos - left.to(sample_pos.dtype))
    left_vals = seq.index_select(0, left)
    right_vals = seq.index_select(0, right)
    while weight.ndim < left_vals.ndim:
        weight = weight.unsqueeze(-1)
    return left_vals * (1.0 - weight) + right_vals * weight


def _nearest_resample_sequence(seq: torch.Tensor, sample_pos: torch.Tensor) -> torch.Tensor:
    length = int(seq.shape[0])
    idx = torch.round(sample_pos).long().clamp(0, length - 1)
    return seq.index_select(0, idx)


def _resample_transform_sequence(seq: torch.Tensor, sample_pos: torch.Tensor) -> torch.Tensor:
    # The paper specifies temporal resampling and explicitly calls out nearest
    # neighbor only for masks. We keep continuous trajectories on a simple
    # linear resampling path instead of inventing a more complex operator.
    rotvec = matrix_to_axis_angle(seq[:, :3, :3])
    trans = seq[:, :3, 3]
    rotvec_rs = _linear_resample_sequence(rotvec, sample_pos)
    trans_rs = _linear_resample_sequence(trans, sample_pos)
    out = torch.eye(4, dtype=seq.dtype).view(1, 4, 4).repeat(rotvec_rs.shape[0], 1, 1)
    out[:, :3, :3] = axis_angle_to_matrix(rotvec_rs)
    out[:, :3, 3] = trans_rs
    return out


def _apply_rigid_transform_to_pose_sequence(seq: torch.Tensor, rot: torch.Tensor, trans: torch.Tensor) -> torch.Tensor:
    out = seq.clone()
    out[:, :3, :3] = torch.matmul(rot.unsqueeze(0), seq[:, :3, :3])
    out[:, :3, 3] = torch.matmul(seq[:, :3, 3], rot.transpose(0, 1)) + trans
    return out


def _apply_rigid_transform_to_points(seq: torch.Tensor, rot: torch.Tensor, trans: torch.Tensor) -> torch.Tensor:
    return torch.matmul(seq, rot.transpose(0, 1)) + trans


def _apply_uniform_scale_to_pose_sequence(seq: torch.Tensor, scale: float) -> torch.Tensor:
    out = seq.clone()
    out[:, :3, 3] = out[:, :3, 3] * float(scale)
    return out


def _apply_uniform_scale_to_points(seq: torch.Tensor, scale: float) -> torch.Tensor:
    return seq * float(scale)


def augment_training_sample(sample: dict[str, object], config: PIOMPaperAugmentationConfig) -> dict[str, object]:
    length = int(len(sample['frame_ids']))
    if length <= 0:
        raise RuntimeError('empty sequence in training sample')

    resample_scale = torch.empty((), dtype=torch.float32).uniform_(
        config.temporal_resample_min_scale,
        config.temporal_resample_max_scale,
    ).item()
    new_len = max(1, min(config.max_seq_len, int(round(length * resample_scale))))
    sample_pos = torch.linspace(0, length - 1, new_len, dtype=torch.float32)
    synchronized_scale = 1.0
    if config.synchronized_scaling_enabled:
        synchronized_scale = torch.empty((), dtype=torch.float32).uniform_(
            config.synchronized_scaling_min_scale,
            config.synchronized_scaling_max_scale,
        ).item()

    rot = _sample_uniform_so3(dtype=torch.float32) if config.rotation_so3 else torch.eye(3, dtype=torch.float32)
    trans = torch.randn(3, dtype=torch.float32) * float(config.translation_sigma_m)

    transform_keys = (
        'input_cam_T_wrist',
        'input_cam_T_object',
        'target_cam_T_wrist',
        'target_cam_T_object',
    )
    point_keys = (
        'input_hand_pcd',
        'input_object_pcd',
        'target_hand_pcd',
        'target_object_pcd',
        'target_hand_joints_3d',
    )
    linear_sequence_keys = (
        'input_mano_pose',
        'target_mano_pose',
    )
    optional_linear_sequence_keys = (
        'input_mano_shape',
        'target_mano_shape',
    )
    nearest_sequence_keys = (
        'frame_ids',
        'input_hand_valid_mask',
        'input_object_valid_mask',
        'input_depth_valid_mask',
        'target_hand_valid_mask',
        'target_object_valid_mask',
        'target_depth_valid_mask',
    )

    augmented = dict(sample)
    for key in transform_keys:
        seq = _to_tensor_local(sample[key]).to(torch.float32)
        seq = _resample_transform_sequence(seq, sample_pos)
        if config.synchronized_scaling_enabled:
            seq = _apply_uniform_scale_to_pose_sequence(seq, synchronized_scale)
        seq = _apply_rigid_transform_to_pose_sequence(seq, rot, trans)
        augmented[key] = seq
    for key in point_keys:
        seq = _to_tensor_local(sample[key]).to(torch.float32)
        seq = _linear_resample_sequence(seq, sample_pos)
        if config.synchronized_scaling_enabled:
            seq = _apply_uniform_scale_to_points(seq, synchronized_scale)
        seq = _apply_rigid_transform_to_points(seq, rot, trans)
        augmented[key] = seq
    for key in linear_sequence_keys:
        seq = _to_tensor_local(sample[key]).to(torch.float32)
        augmented[key] = _linear_resample_sequence(seq, sample_pos)
    for key in optional_linear_sequence_keys:
        seq = _to_tensor_local(sample[key])
        # Some DexYCB rows carry MANO shape as a true per-frame sequence while
        # others collapse to a constant vector. Only the sequence-shaped case
        # should follow temporal resampling.
        if seq.ndim >= 2 and int(seq.shape[0]) == length:
            augmented[key] = _linear_resample_sequence(seq.to(torch.float32), sample_pos)
    for key in nearest_sequence_keys:
        seq = _to_tensor_local(sample[key])
        augmented[key] = _nearest_resample_sequence(seq, sample_pos)

    return augmented


def build_training_loader(config: PIOMTrainConfig, ctx: DistributedContext):
    dataset = DexYCBPIOMDataset(stage=config.stage, split_name=config.split_name, manifest_root=config.manifest_root)
    if config.batch_size <= 0:
        raise RuntimeError('batch_size must be positive')
    if ctx.enabled:
        if config.batch_size % ctx.world_size != 0:
            raise RuntimeError(
                f'global batch_size {config.batch_size} must be divisible by world_size {ctx.world_size}'
            )
        local_batch_size = config.batch_size // ctx.world_size
        if local_batch_size <= 0:
            raise RuntimeError(
                f'global batch_size {config.batch_size} is too small for world_size {ctx.world_size}'
            )
        sampler = DistributedSampler(dataset, shuffle=config.shuffle, drop_last=False)
    else:
        local_batch_size = config.batch_size
        sampler = None

    def collate_with_aug(samples: list[dict[str, object]]) -> dict[str, object]:
        if config.enable_paper_augmentation:
            augmented = [augment_training_sample(sample, config.paper_augmentation) for sample in samples]
        else:
            augmented = samples
        return collate_piom_batch(augmented)

    use_workers = max(int(config.dataloader_num_workers), 0)
    loader_kwargs = {
        'dataset': dataset,
        'batch_size': local_batch_size,
        'shuffle': config.shuffle if sampler is None else False,
        'sampler': sampler,
        'collate_fn': collate_with_aug,
        'num_workers': use_workers,
        'pin_memory': bool(config.dataloader_pin_memory and ctx.device.type == 'cuda'),
    }
    if use_workers > 0:
        loader_kwargs['persistent_workers'] = bool(config.dataloader_persistent_workers)
        loader_kwargs['prefetch_factor'] = max(int(config.dataloader_prefetch_factor), 1)
    loader = DataLoader(
        **loader_kwargs,
    )
    return loader, sampler


def _object_shape_summary(batch: dict[str, object]) -> list[int] | list[list[int]]:
    object_pcd = batch['input_object_pcd']
    if isinstance(object_pcd, list):
        return [list(x.shape) for x in object_pcd]
    return list(object_pcd.shape)


def train_step(
    model: PIOMModel | DistributedDataParallel,
    loss_fn: PIOMLoss,
    optimizer: Adam,
    scaler,
    batch: dict[str, object],
    config: PIOMTrainConfig,
    device: torch.device,
    ctx: DistributedContext,
) -> dict[str, object]:
    batch_on_device = move_batch_to_device(batch, device)
    model.train()
    optimizer.zero_grad(set_to_none=True)

    tracked_param = None
    before = None
    if config.collect_debug_metrics:
        tracked_param = next(param for param in model.parameters() if param.requires_grad)
        before = tracked_param.detach().clone()

    with make_autocast_context(config, device):
        pred = model(batch_on_device)
        losses = loss_fn(pred, batch_on_device)
        total = losses['total']

    if scaler.is_enabled():
        scaler.scale(total).backward()
        if config.collect_debug_metrics:
            scaler.unscale_(optimizer)
    else:
        total.backward()

    grad_norm_tensor = torch.zeros((), dtype=torch.float32, device=device)
    if config.collect_debug_metrics:
        for param in model.parameters():
            if param.grad is None:
                continue
            grad_norm_tensor = grad_norm_tensor + param.grad.detach().float().pow(2).sum()
        grad_norm_tensor = grad_norm_tensor.sqrt()

    if scaler.is_enabled():
        scaler.step(optimizer)
        scaler.update()
    else:
        optimizer.step()

    update_norm_tensor = torch.zeros((), dtype=torch.float32, device=device)
    if config.collect_debug_metrics and tracked_param is not None and before is not None:
        update_norm_tensor = (tracked_param.detach() - before).float().pow(2).sum().sqrt()

    metric_tensor = torch.stack([
        total.detach().float(),
        losses['rec'].detach().float(),
        losses['rec_object_pc'].detach().float(),
        losses['rec_hand_pc'].detach().float(),
        losses['rec_joint_angle'].detach().float(),
        losses['smooth'].detach().float(),
        losses['penetration'].detach().float(),
        grad_norm_tensor,
        update_norm_tensor,
    ])
    metric_tensor = average_tensor_across_ranks(metric_tensor, ctx)
    global_batch_size = sum_int_across_ranks(int(batch['sequence_length'].shape[0]), ctx, device)

    metrics = {
        'batch_size': global_batch_size,
        'loss_total': float(metric_tensor[0].item()),
        'loss_rec': float(metric_tensor[1].item()),
        'loss_rec_object_pc': float(metric_tensor[2].item()),
        'loss_rec_hand_pc': float(metric_tensor[3].item()),
        'loss_rec_joint_angle': float(metric_tensor[4].item()),
        'loss_smooth': float(metric_tensor[5].item()),
        'loss_penetration': float(metric_tensor[6].item()),
        'device': str(device),
        'world_size': ctx.world_size,
    }
    if config.collect_debug_metrics:
        metrics['grad_norm'] = float(metric_tensor[7].item())
        metrics['tracked_param_update_norm'] = float(metric_tensor[8].item())
        metrics['sequence_length'] = batch['sequence_length'].tolist()
        metrics['input_object_shape'] = _object_shape_summary(batch)
    return metrics


def summarize_benchmark_step_metrics(step_metrics: list[dict[str, object]], warmup_steps: int) -> dict[str, object] | None:
    if not step_metrics or 'step_time_sec' not in step_metrics[0]:
        return None
    rows = step_metrics[warmup_steps:] if warmup_steps < len(step_metrics) else step_metrics
    if not rows:
        return None
    step_times = torch.tensor([float(row['step_time_sec']) for row in rows], dtype=torch.float32)
    data_times = torch.tensor([float(row['data_time_sec']) for row in rows], dtype=torch.float32)
    samples_per_sec = torch.tensor([float(row['samples_per_sec']) for row in rows], dtype=torch.float32)
    summary = {
        'warmup_steps': int(warmup_steps),
        'measured_steps': int(len(rows)),
        'step_time_mean_sec': float(step_times.mean().item()),
        'step_time_p50_sec': float(step_times.quantile(0.5).item()),
        'step_time_p90_sec': float(step_times.quantile(0.9).item()),
        'data_time_mean_sec': float(data_times.mean().item()),
        'data_time_p50_sec': float(data_times.quantile(0.5).item()),
        'data_time_p90_sec': float(data_times.quantile(0.9).item()),
        'samples_per_sec_mean': float(samples_per_sec.mean().item()),
        'samples_per_sec_p50': float(samples_per_sec.quantile(0.5).item()),
        'samples_per_sec_p90': float(samples_per_sec.quantile(0.9).item()),
    }
    if 'max_memory_mb' in rows[0]:
        memory = torch.tensor([float(row['max_memory_mb']) for row in rows], dtype=torch.float32)
        summary['max_memory_mb_mean'] = float(memory.mean().item())
        summary['max_memory_mb_max'] = float(memory.max().item())
    return summary


def run_training_steps(
    model: PIOMModel | DistributedDataParallel,
    loss_fn: PIOMLoss,
    optimizer: Adam,
    config: PIOMTrainConfig,
    device: torch.device | None = None,
    ctx: DistributedContext | None = None,
    on_main_step=None,
) -> list[dict[str, object]]:
    ctx = init_distributed_context(config.device) if ctx is None else ctx
    device = ctx.device if device is None else device
    validate_step_epoch_contract(config.num_steps, config.num_epochs, label=f'{config.stage}/{config.split_name}')
    loader, sampler = build_training_loader(config, ctx)
    scaler = create_grad_scaler(config, ctx)
    iterator = iter(loader)
    step_metrics: list[dict[str, object]] = []
    total_steps = int(config.num_steps)
    if total_steps <= 0 and config.num_epochs > 0:
        total_steps = int(config.num_epochs) * len(loader)
    if total_steps <= 0:
        raise RuntimeError('training requires either num_steps > 0 or num_epochs > 0')
    epoch_idx = 0
    if sampler is not None:
        sampler.set_epoch(epoch_idx)
    for step_idx in range(total_steps):
        batch_fetch_start = time.perf_counter()
        try:
            batch = next(iterator)
        except StopIteration:
            epoch_idx += 1
            if sampler is not None:
                sampler.set_epoch(epoch_idx)
            iterator = iter(loader)
            batch = next(iterator)
        data_time_sec = time.perf_counter() - batch_fetch_start
        if config.enable_benchmark_metrics and device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        step_start = time.perf_counter()
        metrics = train_step(model, loss_fn, optimizer, scaler, batch, config, device, ctx)
        if config.enable_benchmark_metrics and device.type == 'cuda':
            torch.cuda.synchronize(device)
        step_time_sec = time.perf_counter() - step_start
        if is_main_process(ctx):
            metrics['step'] = step_idx
            metrics['stage'] = config.stage
            metrics['split_name'] = config.split_name
            if config.enable_benchmark_metrics:
                metrics['data_time_sec'] = data_time_sec
                metrics['step_time_sec'] = step_time_sec
                metrics['samples_per_sec'] = float(metrics['batch_size']) / max(step_time_sec, 1e-8)
                if device.type == 'cuda':
                    metrics['max_memory_mb'] = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))
            step_metrics.append(metrics)
            if on_main_step is not None:
                on_main_step(step_idx, total_steps, metrics, model)
    return step_metrics


def run_training(config: PIOMTrainConfig) -> dict[str, object]:
    model, loss_fn, optimizer, ctx = create_training_state(config)
    try:
        step_metrics = run_training_steps(model, loss_fn, optimizer, config, device=ctx.device, ctx=ctx)
        result = {
            'config': {
                **asdict(config),
                'manifest_root': str(config.manifest_root),
                'resolved_device': str(ctx.device),
                'world_size': ctx.world_size,
            },
            'steps': step_metrics,
        }
        benchmark_summary = summarize_benchmark_step_metrics(step_metrics, config.benchmark_warmup_steps)
        if benchmark_summary is not None:
            result['benchmark_summary'] = benchmark_summary
        return result
    finally:
        cleanup_distributed(ctx)


def main() -> None:
    ap = argparse.ArgumentParser(description='Run the first formal PIOM training loop on DexYCB manifests')
    ap.add_argument('--stage', choices=('pretrain', 'finetune'), required=True)
    ap.add_argument('--split_name', required=True)
    ap.add_argument('--manifest_root', default=str(DEFAULT_MANIFEST_ROOT))
    ap.add_argument('--batch_size', type=int, default=16)
    ap.add_argument('--learning_rate', type=float, default=1e-4)
    ap.add_argument('--weight_decay', type=float, default=0.0)
    ap.add_argument('--lambda_object_pc', type=float, default=1.0)
    ap.add_argument('--lambda_joint_angle', type=float, default=1.0)
    ap.add_argument('--num_steps', type=int, default=0)
    ap.add_argument('--num_epochs', type=int, default=0)
    ap.add_argument('--shuffle', action='store_true')
    ap.add_argument('--device', default='auto')
    ap.add_argument('--disable_paper_augmentation', action='store_true')
    ap.add_argument('--disable_rotation_so3', action='store_true')
    ap.add_argument('--translation_noise_std', type=float, default=0.2)
    ap.add_argument('--temporal_resample_min_scale', type=float, default=0.7)
    ap.add_argument('--temporal_resample_max_scale', type=float, default=1.3)
    ap.add_argument('--enable_synchronized_scaling', action='store_true')
    ap.add_argument('--synchronized_scaling_min_scale', type=float, default=1.0)
    ap.add_argument('--synchronized_scaling_max_scale', type=float, default=1.0)
    ap.add_argument('--dataloader_num_workers', type=int, default=4)
    ap.add_argument('--disable_dataloader_pin_memory', action='store_true')
    ap.add_argument('--disable_dataloader_persistent_workers', action='store_true')
    ap.add_argument('--dataloader_prefetch_factor', type=int, default=4)
    ap.add_argument('--mixed_precision', choices=('none', 'bf16', 'fp16'), default='none')
    ap.add_argument('--disable_tf32', action='store_true')
    ap.add_argument('--collect_debug_metrics', action='store_true')
    ap.add_argument('--enable_benchmark_metrics', action='store_true')
    ap.add_argument('--benchmark_warmup_steps', type=int, default=10)
    args = ap.parse_args()

    validate_step_epoch_contract(args.num_steps, args.num_epochs, label=f'{args.stage}/{args.split_name}')

    result = run_training(PIOMTrainConfig(
        stage=args.stage,
        split_name=args.split_name,
        manifest_root=args.manifest_root,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        lambda_object_pc=args.lambda_object_pc,
        lambda_joint_angle=args.lambda_joint_angle,
        num_steps=args.num_steps,
        num_epochs=args.num_epochs,
        shuffle=args.shuffle,
        device=args.device,
        dataloader_num_workers=args.dataloader_num_workers,
        dataloader_pin_memory=not args.disable_dataloader_pin_memory,
        dataloader_persistent_workers=not args.disable_dataloader_persistent_workers,
        dataloader_prefetch_factor=args.dataloader_prefetch_factor,
        enable_tf32=not args.disable_tf32,
        mixed_precision=args.mixed_precision,
        collect_debug_metrics=args.collect_debug_metrics,
        enable_benchmark_metrics=args.enable_benchmark_metrics,
        benchmark_warmup_steps=args.benchmark_warmup_steps,
        enable_paper_augmentation=not args.disable_paper_augmentation,
        paper_augmentation=PIOMPaperAugmentationConfig(
            rotation_so3=not args.disable_rotation_so3,
            translation_sigma_m=args.translation_noise_std,
            temporal_resample_min_scale=args.temporal_resample_min_scale,
            temporal_resample_max_scale=args.temporal_resample_max_scale,
            synchronized_scaling_enabled=args.enable_synchronized_scaling,
            synchronized_scaling_min_scale=args.synchronized_scaling_min_scale,
            synchronized_scaling_max_scale=args.synchronized_scaling_max_scale,
        ),
    ))
    rank = int(os.environ.get('RANK', '0'))
    if rank == 0:
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
