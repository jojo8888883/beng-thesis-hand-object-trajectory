#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from piom.data.dexycb_training_dataset import DexYCBPIOMDataset
from piom.losses.piom_losses import PIOMLoss


def _to_torch_sample(sample: dict[str, object]) -> dict[str, object]:
    converted: dict[str, object] = {}
    for key, value in sample.items():
        if isinstance(value, torch.Tensor):
            converted[key] = value
        elif hasattr(value, 'shape'):
            converted[key] = torch.from_numpy(value)
        else:
            converted[key] = value
    return converted


def main() -> None:
    ap = argparse.ArgumentParser(description='Run a smoke test for PIOM geometry reconstruction and losses on one DexYCB sample')
    ap.add_argument('--stage', choices=('pretrain', 'finetune'), required=True)
    ap.add_argument('--split_name', required=True)
    ap.add_argument('--index', type=int, default=0)
    ap.add_argument('--manifest_root', default='./_DATA/paper_repro/dexycb/derived/piom_training_data/manifests')
    ap.add_argument('--prediction_source', choices=('target', 'input'), default='target')
    args = ap.parse_args()

    dataset = DexYCBPIOMDataset(stage=args.stage, split_name=args.split_name, manifest_root=Path(args.manifest_root))
    sample = _to_torch_sample(dataset[args.index])

    if args.prediction_source == 'target':
        pred = {
            'cam_T_wrist': sample['target_cam_T_wrist'],
            'mano_pose': sample['target_mano_pose'],
            'cam_T_object': sample['target_cam_T_object'],
        }
    else:
        pred = {
            'cam_T_wrist': sample['input_cam_T_wrist'],
            'mano_pose': sample['input_mano_pose'],
            'cam_T_object': sample['input_cam_T_object'],
        }

    losses = PIOMLoss()(pred, sample)
    pred_object_pcd = losses['pred_object_pcd']
    if isinstance(pred_object_pcd, list):
        pred_object_shape = list(pred_object_pcd[0].shape)
    else:
        pred_object_shape = list(pred_object_pcd.shape)
    summary = {
        'stage': args.stage,
        'split_name': args.split_name,
        'index': args.index,
        'prediction_source': args.prediction_source,
        'sequence_id': sample['sequence_id'],
        'object_name': sample['object_name'],
        'object_mesh_path': sample['object_mesh_path'],
        'losses': {
            'total': float(losses['total']),
            'rec': float(losses['rec']),
            'rec_object_pc': float(losses['rec_object_pc']),
            'rec_hand_pc': float(losses['rec_hand_pc']),
            'rec_joint_angle': float(losses['rec_joint_angle']),
            'smooth': float(losses['smooth']),
            'penetration': float(losses['penetration']),
        },
        'pred_hand_pcd_shape': list(losses['pred_hand_pcd'].shape),
        'pred_object_pcd_shape': pred_object_shape,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
