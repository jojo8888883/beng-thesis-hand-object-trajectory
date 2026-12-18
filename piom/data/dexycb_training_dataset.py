#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

DEFAULT_MANIFEST_ROOT = Path('./_DATA/paper_repro/dexycb/derived/piom_training_data/manifests')
STAGES = ('pretrain', 'finetune')
SEQUENCE_TENSOR_KEYS = {
    'frame_ids',
    'input_cam_T_wrist',
    'input_mano_pose',
    'input_cam_T_object',
    'input_hand_valid_mask',
    'input_hand_pcd',
    'input_object_valid_mask',
    'input_object_pcd',
    'input_depth_valid_mask',
    'target_cam_T_wrist',
    'target_mano_pose',
    'target_hand_joints_3d',
    'target_cam_T_object',
    'target_hand_valid_mask',
    'target_hand_pcd',
    'target_object_valid_mask',
    'target_object_pcd',
    'target_depth_valid_mask',
}
NON_SEQUENCE_TENSOR_KEYS = {
    'K',
    'input_mano_shape',
    'target_mano_shape',
}


def get_np():
    import numpy as np
    return np


def load_json(path: Path) -> dict | list:
    return json.loads(path.read_text(encoding='utf-8'))


def canonicalize_mano_shape(arr):
    np = get_np()
    arr = np.asarray(arr)
    if arr.ndim == 1:
        return arr.astype(np.float32)
    if arr.ndim == 2:
        if arr.shape[0] == 0:
            return arr.astype(np.float32)
        first = arr[0]
        if np.allclose(arr, first[None, :]):
            return first.astype(np.float32)
    return arr.astype(np.float32)


class DexYCBPIOMDataset(Dataset):
    def __init__(self, stage: str, split_name: str, manifest_root: str | Path = DEFAULT_MANIFEST_ROOT):
        if stage not in STAGES:
            raise ValueError(f'unsupported stage: {stage}')
        self.stage = stage
        self.split_name = split_name
        self.manifest_root = Path(manifest_root).resolve()
        self.rows = load_json(self.manifest_root / stage / f'{split_name}.json')
        if not isinstance(self.rows, list):
            raise RuntimeError(f'manifest rows must be a list: {stage}/{split_name}')
        if not self.rows:
            raise RuntimeError(f'no rows in manifest: {stage}/{split_name}')

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, object]:
        row = self.rows[index]
        np = get_np()
        gt = np.load(row['gt_sequence_file'], allow_pickle=True)
        if self.stage == 'pretrain':
            inp = np.load(row['perturbed_sequence_file'], allow_pickle=True)
            sample = {
                'stage': self.stage,
                'split_name': self.split_name,
                'sequence_id': row['sequence_id'],
                'sequence_name': row['sequence_name'],
                'camera_serial': row['camera_serial'],
                'object_name': row['object_name'],
                'object_mesh_path': str(gt['object_mesh_path']),
                'perturbation_name': row['perturbation_name'],
                'frame_ids': gt['frame_ids'],
                'K': gt['K'],
                'input_cam_T_wrist': inp['input_cam_T_wrist'],
                'input_mano_pose': inp['input_mano_pose'],
                'input_mano_shape': canonicalize_mano_shape(inp['mano_shape']),
                'input_cam_T_object': inp['input_cam_T_object'],
                'input_hand_valid_mask': inp['hand_valid_mask'],
                'input_hand_pcd': inp['hand_pcd'],
                'input_object_valid_mask': inp['object_valid_mask'],
                'input_object_pcd': inp['object_pcd'],
                'input_depth_valid_mask': gt['depth_valid_mask'],
                'target_cam_T_wrist': gt['cam_T_wrist'],
                'target_mano_pose': gt['mano_pose'],
                'target_mano_shape': canonicalize_mano_shape(gt['mano_shape']),
                'target_hand_joints_3d': gt['hand_joints_3d'],
                'target_cam_T_object': gt['cam_T_object'],
                'target_hand_valid_mask': gt['hand_valid_mask'],
                'target_hand_pcd': gt['hand_pcd'],
                'target_object_valid_mask': gt['object_valid_mask'],
                'target_object_pcd': gt['object_pcd'],
                'target_depth_valid_mask': gt['depth_valid_mask'],
            }
        else:
            inp = np.load(row['parsed_sequence_file'], allow_pickle=True)
            sample = {
                'stage': self.stage,
                'split_name': self.split_name,
                'sequence_id': row['sequence_id'],
                'sequence_name': row['sequence_name'],
                'camera_serial': row['camera_serial'],
                'object_name': row['object_name'],
                'object_mesh_path': str(gt['object_mesh_path']),
                'frame_ids': gt['frame_ids'],
                'K': gt['K'],
                'input_cam_T_wrist': inp['cam_T_wrist'],
                'input_mano_pose': inp['mano_pose'],
                'input_mano_shape': canonicalize_mano_shape(inp['mano_shape']),
                'input_cam_T_object': inp['cam_T_object'],
                'input_hand_valid_mask': inp['hand_valid_mask'],
                'input_hand_pcd': inp['hand_pcd'],
                'input_object_valid_mask': inp['object_valid_mask'],
                'input_object_pcd': inp['object_pcd'],
                'input_depth_valid_mask': inp['depth_valid_mask'],
                'target_cam_T_wrist': gt['cam_T_wrist'],
                'target_mano_pose': gt['mano_pose'],
                'target_mano_shape': canonicalize_mano_shape(gt['mano_shape']),
                'target_hand_joints_3d': gt['hand_joints_3d'],
                'target_cam_T_object': gt['cam_T_object'],
                'target_hand_valid_mask': gt['hand_valid_mask'],
                'target_hand_pcd': gt['hand_pcd'],
                'target_object_valid_mask': gt['object_valid_mask'],
                'target_object_pcd': gt['object_pcd'],
                'target_depth_valid_mask': gt['depth_valid_mask'],
            }
        return sample


def summarize_sample(sample: dict[str, object]) -> dict[str, object]:
    summary: dict[str, object] = {}
    for key, value in sample.items():
        if hasattr(value, 'shape'):
            summary[key] = {'shape': list(value.shape), 'dtype': str(value.dtype)}
        else:
            summary[key] = value
    return summary


def _to_tensor(value):
    np = get_np()
    if isinstance(value, torch.Tensor):
        return value
    if isinstance(value, np.ndarray):
        return torch.from_numpy(value)
    return torch.as_tensor(value)


def collate_piom_batch(samples: list[dict[str, object]]) -> dict[str, object]:
    if not samples:
        raise RuntimeError('empty sample list')
    batch_size = len(samples)
    lengths = [int(len(sample['frame_ids'])) for sample in samples]
    max_len = max(lengths)

    batch: dict[str, object] = {
        'stage': samples[0]['stage'],
        'split_name': samples[0]['split_name'],
        'sequence_length': torch.tensor(lengths, dtype=torch.long),
        'time_mask': torch.zeros((batch_size, max_len), dtype=torch.bool),
    }
    for i, length in enumerate(lengths):
        batch['time_mask'][i, :length] = True

    example = samples[0]
    metadata_keys = {'stage', 'split_name', 'sequence_id', 'sequence_name', 'camera_serial', 'object_name', 'object_mesh_path', 'perturbation_name'}
    for key in metadata_keys:
        if key in example:
            batch[key] = [sample.get(key) for sample in samples]

    for key, value in example.items():
        if key in metadata_keys:
            continue
        if not hasattr(value, 'shape'):
            batch[key] = [sample[key] for sample in samples]
            continue
        if key in SEQUENCE_TENSOR_KEYS:
            is_sequence = True
        elif key in NON_SEQUENCE_TENSOR_KEYS:
            is_sequence = False
        else:
            is_sequence = len(value.shape) >= 1 and int(value.shape[0]) == lengths[0]
        if is_sequence:
            tensors = [_to_tensor(sample[key]) for sample in samples]
            same_tail_shape = all(tuple(t.shape[1:]) == tuple(tensors[0].shape[1:]) for t in tensors)
            if same_tail_shape:
                padded = torch.zeros((batch_size, max_len, *tensors[0].shape[1:]), dtype=tensors[0].dtype)
                for i, tensor_i in enumerate(tensors):
                    cur_len = lengths[i]
                    if int(tensor_i.shape[0]) != cur_len:
                        raise RuntimeError(f'sequence field length mismatch for {key}: {tensor_i.shape[0]} vs {cur_len}')
                    padded[i, :cur_len] = tensor_i
                batch[key] = padded
            else:
                ragged = []
                for i, tensor_i in enumerate(tensors):
                    cur_len = lengths[i]
                    if int(tensor_i.shape[0]) != cur_len:
                        raise RuntimeError(f'sequence field length mismatch for {key}: {tensor_i.shape[0]} vs {cur_len}')
                    ragged.append(tensor_i)
                batch[key] = ragged
        else:
            tensors = [_to_tensor(sample[key]) for sample in samples]
            same_shape = all(tuple(t.shape) == tuple(tensors[0].shape) for t in tensors)
            batch[key] = torch.stack(tensors, dim=0) if same_shape else tensors
    return batch


def summarize_batch(batch: dict[str, object]) -> dict[str, object]:
    summary: dict[str, object] = {}
    for key, value in batch.items():
        if hasattr(value, 'shape'):
            summary[key] = {'shape': list(value.shape), 'dtype': str(value.dtype)}
        else:
            summary[key] = value
    return summary


def build_dataloader(stage: str, split_name: str, batch_size: int, manifest_root: str | Path = DEFAULT_MANIFEST_ROOT, shuffle: bool = False) -> DataLoader:
    dataset = DexYCBPIOMDataset(stage=stage, split_name=split_name, manifest_root=manifest_root)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_piom_batch)


def main() -> None:
    ap = argparse.ArgumentParser(description='Inspect DexYCB PIOM dataset samples from pretrain/fine-tune manifests')
    ap.add_argument('--stage', choices=STAGES, required=True)
    ap.add_argument('--split_name', required=True)
    ap.add_argument('--index', type=int, default=0)
    ap.add_argument('--manifest_root', default=str(DEFAULT_MANIFEST_ROOT))
    ap.add_argument('--batch_size', type=int, default=0, help='0 means inspect a single sample; >0 means inspect one collated batch')
    args = ap.parse_args()

    dataset = DexYCBPIOMDataset(stage=args.stage, split_name=args.split_name, manifest_root=args.manifest_root)
    if args.batch_size > 0:
        loader = build_dataloader(stage=args.stage, split_name=args.split_name, batch_size=args.batch_size, manifest_root=args.manifest_root, shuffle=False)
        batch = next(iter(loader))
        print(json.dumps({
            'length': len(dataset),
            'batch_summary': summarize_batch(batch),
        }, ensure_ascii=False, indent=2))
    else:
        sample = dataset[args.index]
        print(json.dumps({
            'length': len(dataset),
            'sample_summary': summarize_sample(sample),
        }, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
