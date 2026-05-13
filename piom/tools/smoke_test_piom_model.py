#!/usr/bin/env python3
from __future__ import annotations

import json

from piom.data.dexycb_training_dataset import DexYCBPIOMDataset, build_dataloader, collate_piom_batch
from piom.losses.piom_losses import PIOMLoss
from piom.models.piom_model import PIOMModel, PIOMModelConfig


def summarize_case(name: str, batch: dict[str, object]) -> dict[str, object]:
    model = PIOMModel(PIOMModelConfig())
    pred = model(batch)
    losses = PIOMLoss()(pred, batch)
    object_pcd = batch['input_object_pcd']
    if isinstance(object_pcd, list):
        input_object_shape = [list(x.shape) for x in object_pcd]
    else:
        input_object_shape = list(object_pcd.shape)
    return {
        'case': name,
        'batch_size': int(batch['sequence_length'].shape[0]),
        'sequence_length': batch['sequence_length'].tolist(),
        'input_object_shape': input_object_shape,
        'pred_cam_T_wrist_shape': list(pred['cam_T_wrist'].shape),
        'pred_mano_pose_shape': list(pred['mano_pose'].shape),
        'pred_cam_T_object_shape': list(pred['cam_T_object'].shape),
        'loss_total': float(losses['total']),
        'loss_rec': float(losses['rec']),
        'loss_smooth': float(losses['smooth']),
        'loss_penetration': float(losses['penetration']),
    }


def main() -> None:
    ds = DexYCBPIOMDataset(stage='finetune', split_name='s0_train')
    loader = build_dataloader(stage='finetune', split_name='s0_train', batch_size=2, shuffle=False)
    regular_batch = next(iter(loader))

    base_len = len(ds[0]['frame_ids'])
    ragged_idx = None
    for i in range(1, len(ds)):
        if ds[i]['object_name'] != ds[0]['object_name'] and len(ds[i]['frame_ids']) != base_len:
            ragged_idx = i
            break
    if ragged_idx is None:
        raise RuntimeError('failed to find mixed-object, mixed-length ragged batch for smoke test')
    ragged_batch = collate_piom_batch([ds[0], ds[ragged_idx]])

    print(json.dumps({
        'regular': summarize_case('regular', regular_batch),
        'ragged': summarize_case('ragged', ragged_batch),
    }, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
