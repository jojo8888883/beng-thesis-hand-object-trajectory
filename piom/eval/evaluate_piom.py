#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import torch
from pytorch3d.ops import knn_points

from piom.data.dexycb_training_dataset import DEFAULT_MANIFEST_ROOT, DexYCBPIOMDataset, collate_piom_batch
from piom.geometry.reconstruction import reconstruct_hand_joints, reconstruct_object_pcd_and_normals
from piom.models.piom_model import PIOMModel, PIOMModelConfig
from piom.training.train_piom import move_batch_to_device, resolve_device


@dataclass
class EvalConfig:
    stage: str
    split_name: str
    manifest_root: str | Path = DEFAULT_MANIFEST_ROOT
    device: str = 'auto'
    checkpoint: str = ''
    limit: int = 0


def _valid_indices(mask: torch.Tensor) -> torch.Tensor:
    return torch.nonzero(mask.bool(), as_tuple=False).flatten()


def _discrete_frechet_distance(seq_a: torch.Tensor, seq_b: torch.Tensor) -> float:
    if seq_a.shape[0] == 0 or seq_b.shape[0] == 0:
        return 0.0
    dist = torch.cdist(seq_a, seq_b)
    ca = torch.empty_like(dist)
    for i in range(dist.shape[0]):
        for j in range(dist.shape[1]):
            if i == 0 and j == 0:
                ca[i, j] = dist[i, j]
            elif i == 0:
                ca[i, j] = torch.maximum(ca[i, j - 1], dist[i, j])
            elif j == 0:
                ca[i, j] = torch.maximum(ca[i - 1, j], dist[i, j])
            else:
                prev = torch.minimum(torch.minimum(ca[i - 1, j], ca[i - 1, j - 1]), ca[i, j - 1])
                ca[i, j] = torch.maximum(prev, dist[i, j])
    return float(ca[-1, -1].item())


def _mean_jerk(seq: torch.Tensor) -> float:
    if seq.shape[0] < 4:
        return 0.0
    jerk = seq[3:] - 3 * seq[2:-1] + 3 * seq[1:-2] - seq[:-3]
    return float(torch.linalg.norm(jerk, dim=-1).mean().item())


def _squeeze_batch(x):
    if isinstance(x, list):
        return x[0]
    if isinstance(x, torch.Tensor) and x.shape[0] == 1:
        return x[0]
    return x


def build_prediction_batch(batch: dict[str, object], model: PIOMModel | None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | list[torch.Tensor], torch.Tensor]:
    if model is None:
        pred_cam_T_wrist = batch['input_cam_T_wrist']
        pred_mano_pose = batch['input_mano_pose']
        pred_cam_T_object = batch['input_cam_T_object']
        mano_shape = batch['input_mano_shape']
    else:
        with torch.no_grad():
            pred = model(batch)
        pred_cam_T_wrist = pred['cam_T_wrist']
        pred_mano_pose = pred['mano_pose']
        pred_cam_T_object = pred['cam_T_object']
        mano_shape = batch['target_mano_shape']
    pred_hand_joints = reconstruct_hand_joints(pred_cam_T_wrist, pred_mano_pose, mano_shape)
    pred_object_pcd, _ = reconstruct_object_pcd_and_normals(pred_cam_T_object, batch['object_mesh_path'])
    return pred_cam_T_wrist, pred_mano_pose, pred_cam_T_object, pred_object_pcd, pred_hand_joints


def evaluate_sample(batch: dict[str, object], model: PIOMModel | None) -> dict[str, float | int | str]:
    pred_cam_T_wrist, _, pred_cam_T_object, pred_object_pcd, pred_hand_joints = build_prediction_batch(batch, model)

    target_hand_joints = _squeeze_batch(batch['target_hand_joints_3d'])
    target_object_pcd = _squeeze_batch(batch['target_object_pcd'])
    target_hand_valid = _squeeze_batch(batch['target_hand_valid_mask']).bool()
    target_object_valid = _squeeze_batch(batch['target_object_valid_mask']).bool()
    pred_hand_joints = _squeeze_batch(pred_hand_joints)
    pred_object_pcd = _squeeze_batch(pred_object_pcd)
    pred_cam_T_object = _squeeze_batch(pred_cam_T_object)
    target_cam_T_object = _squeeze_batch(batch['target_cam_T_object'])

    valid_hand_idx = _valid_indices(target_hand_valid)
    valid_object_idx = _valid_indices(target_object_valid)

    if len(valid_hand_idx) > 0:
        hand_err = torch.linalg.norm(pred_hand_joints[valid_hand_idx] - target_hand_joints[valid_hand_idx], dim=-1)
        mpjpe_mm = float(hand_err.mean().item() * 1000.0)
        hand_fd_mm = _discrete_frechet_distance(
            pred_hand_joints[valid_hand_idx].reshape(len(valid_hand_idx), -1),
            target_hand_joints[valid_hand_idx].reshape(len(valid_hand_idx), -1),
        ) * 1000.0
        hand_jk_mm = _mean_jerk(pred_hand_joints[valid_hand_idx].reshape(len(valid_hand_idx), -1)) * 1000.0
    else:
        mpjpe_mm = 0.0
        hand_fd_mm = 0.0
        hand_jk_mm = 0.0

    if len(valid_object_idx) > 0:
        pred_obj_valid = pred_object_pcd[valid_object_idx]
        target_obj_valid = target_object_pcd[valid_object_idx]
        nn = knn_points(pred_obj_valid, target_obj_valid, K=1)
        adds_mm = float(nn.dists[..., 0].sqrt().mean().item() * 1000.0)
        obj_fd_mm = _discrete_frechet_distance(
            pred_cam_T_object[valid_object_idx, :3, 3],
            target_cam_T_object[valid_object_idx, :3, 3],
        ) * 1000.0
        obj_jk_mm = _mean_jerk(pred_cam_T_object[valid_object_idx, :3, 3]) * 1000.0
    else:
        adds_mm = 0.0
        obj_fd_mm = 0.0
        obj_jk_mm = 0.0

    return {
        'sequence_id': batch['sequence_id'][0],
        'object_name': batch['object_name'][0],
        'num_frames': int(batch['sequence_length'][0].item()),
        'valid_hand_frames': int(target_hand_valid.sum().item()),
        'valid_object_frames': int(target_object_valid.sum().item()),
        'mpjpe_mm': mpjpe_mm,
        'adds_mm': adds_mm,
        'fd_hand_mm': hand_fd_mm,
        'fd_object_mm': obj_fd_mm,
        'jk_hand_mm': hand_jk_mm,
        'jk_object_mm': obj_jk_mm,
    }


def aggregate_metrics(items: list[dict[str, float | int | str]]) -> dict[str, float | int]:
    metric_keys = ('mpjpe_mm', 'adds_mm', 'fd_hand_mm', 'fd_object_mm', 'jk_hand_mm', 'jk_object_mm')
    out: dict[str, float | int] = {'num_samples': len(items)}
    for key in metric_keys:
        vals = [float(item[key]) for item in items]
        out[f'mean_{key}'] = float(sum(vals) / len(vals)) if vals else 0.0
    return out


def load_model(checkpoint: str, device: torch.device) -> PIOMModel | None:
    if not checkpoint:
        return None
    payload = torch.load(checkpoint, map_location=device)
    state = payload['model_state_dict'] if isinstance(payload, dict) and 'model_state_dict' in payload else payload
    model = PIOMModel(PIOMModelConfig()).to(device)
    model.load_state_dict(state)
    model.eval()
    return model


def run_eval(config: EvalConfig) -> dict[str, object]:
    device = resolve_device(config.device)
    model = load_model(config.checkpoint, device)
    dataset = DexYCBPIOMDataset(stage=config.stage, split_name=config.split_name, manifest_root=config.manifest_root)
    limit = len(dataset) if config.limit <= 0 else min(len(dataset), config.limit)
    items: list[dict[str, float | int | str]] = []
    for idx in range(limit):
        batch = collate_piom_batch([dataset[idx]])
        batch = move_batch_to_device(batch, device)
        items.append(evaluate_sample(batch, model))
    return {
        'config': {
            'stage': config.stage,
            'split_name': config.split_name,
            'manifest_root': str(config.manifest_root),
            'resolved_device': str(device),
            'checkpoint': config.checkpoint,
            'limit': limit,
            'mode': 'checkpoint' if model is not None else 'input_baseline',
        },
        'aggregate': aggregate_metrics(items),
        'items': items,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description='Evaluate PIOM input-baseline or checkpoint outputs on DexYCB manifests')
    ap.add_argument('--stage', choices=('pretrain', 'finetune'), required=True)
    ap.add_argument('--split_name', required=True)
    ap.add_argument('--manifest_root', default=str(DEFAULT_MANIFEST_ROOT))
    ap.add_argument('--device', default='auto')
    ap.add_argument('--checkpoint', default='')
    ap.add_argument('--limit', type=int, default=0)
    args = ap.parse_args()

    result = run_eval(EvalConfig(
        stage=args.stage,
        split_name=args.split_name,
        manifest_root=args.manifest_root,
        device=args.device,
        checkpoint=args.checkpoint,
        limit=args.limit,
    ))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
