#!/usr/bin/env python3
from __future__ import annotations

import json

from piom.data.dexycb_training_dataset import DexYCBPIOMDataset, collate_piom_batch
from piom.losses.piom_losses import PIOMLoss
from piom.models.piom_model import PIOMModel, PIOMModelConfig
from piom.training.train_piom import (
    DistributedContext,
    PIOMPaperAugmentationConfig,
    PIOMTrainConfig,
    augment_training_sample,
    build_training_loader,
    create_optimizer,
    init_distributed_context,
    resolve_device,
    train_step,
)


def build_components():
    device = resolve_device('cpu')
    ctx = DistributedContext(enabled=False, rank=0, world_size=1, local_rank=0, device=device, backend=None)
    model = PIOMModel(PIOMModelConfig()).to(device)
    loss_fn = PIOMLoss()
    optimizer = create_optimizer(model, learning_rate=1e-4, weight_decay=0.0)
    return model, loss_fn, optimizer, device, ctx


def summarize_case(name: str, stage: str, batch: dict[str, object]) -> dict[str, object]:
    model, loss_fn, optimizer, device, ctx = build_components()
    metrics = train_step(model, loss_fn, optimizer, batch, device, ctx)
    metrics['case'] = name
    metrics['stage'] = stage
    return metrics


def main() -> None:
    ctx = init_distributed_context('cpu')
    pretrain_batch = next(iter(build_training_loader(PIOMTrainConfig(
        stage='pretrain',
        split_name='s0_train',
        batch_size=2,
        shuffle=False,
        device='cpu',
        num_steps=1,
    ), ctx)[0]))
    finetune_batch = next(iter(build_training_loader(PIOMTrainConfig(
        stage='finetune',
        split_name='s0_train',
        batch_size=2,
        shuffle=False,
        device='cpu',
        num_steps=1,
    ), ctx)[0]))

    ds = DexYCBPIOMDataset(stage='finetune', split_name='s0_train')
    ragged_idx = None
    for i in range(1, len(ds)):
        if ds[i]['object_name'] != ds[0]['object_name']:
            ragged_idx = i
            break
    if ragged_idx is None:
        raise RuntimeError('failed to find mixed-object ragged batch for train-step smoke test')
    aug = PIOMPaperAugmentationConfig()
    ragged_batch = collate_piom_batch([
        augment_training_sample(ds[0], aug),
        augment_training_sample(ds[ragged_idx], aug),
    ])

    print(json.dumps({
        'pretrain_regular': summarize_case('regular', 'pretrain', pretrain_batch),
        'finetune_regular': summarize_case('regular', 'finetune', finetune_batch),
        'finetune_ragged': summarize_case('ragged', 'finetune', ragged_batch),
    }, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
