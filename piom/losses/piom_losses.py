#!/usr/bin/env python3
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch3d.transforms import matrix_to_axis_angle

from piom.geometry.reconstruction import reconstruct_hand_pcd, reconstruct_object_pcd_and_normals


def _masked_mean(values: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    if mask is None:
        return values.mean()
    mask = mask.to(dtype=values.dtype)
    while mask.ndim < values.ndim:
        mask = mask.unsqueeze(-1)
    denom = mask.sum().clamp_min(1.0)
    return (values * mask).sum() / denom


def _sequence_l2(pred: torch.Tensor, target: torch.Tensor, valid_mask: torch.Tensor | None) -> torch.Tensor:
    per_point = torch.linalg.norm(pred - target, dim=-1)
    per_frame = per_point.mean(dim=-1)
    return _masked_mean(per_frame, valid_mask)


def _sequence_l2_ragged(pred_list: Iterable[torch.Tensor], target_list: Iterable[torch.Tensor], mask_list: Iterable[torch.Tensor | None]) -> torch.Tensor:
    losses = []
    for pred, target, mask in zip(pred_list, target_list, mask_list):
        target_len = int(target.shape[0])
        pred = pred[:target_len]
        if mask is not None:
            mask = mask[:target_len]
        losses.append(_sequence_l2(pred, target, mask))
    return torch.stack(losses).mean()


def _rotation_velocity_penalty(cam_T: torch.Tensor, valid_mask: torch.Tensor | None) -> torch.Tensor:
    if cam_T.ndim == 3:
        cam_T = cam_T.unsqueeze(0)
        valid_mask = None if valid_mask is None else valid_mask.unsqueeze(0)
    if cam_T.shape[1] < 3:
        return torch.zeros((), dtype=cam_T.dtype, device=cam_T.device)
    rotvec = matrix_to_axis_angle(cam_T[..., :3, :3])
    transl = cam_T[..., :3, 3]
    rel_rot = rotvec[:, 1:] - rotvec[:, :-1]
    vel = transl[:, 1:] - transl[:, :-1]
    alpha = (rel_rot[:, :-1] * rel_rot[:, 1:]).sum(dim=-1)
    gamma = F.cosine_similarity(vel[:, :-1], vel[:, 1:], dim=-1, eps=1e-8)
    penalty = F.relu(-alpha) + F.relu(-gamma)
    if valid_mask is None:
        return penalty.mean()
    third_order_mask = valid_mask[:, :-2] & valid_mask[:, 1:-1] & valid_mask[:, 2:]
    return _masked_mean(penalty, third_order_mask)


def penetration_loss(pred_hand_pcd: torch.Tensor | list[torch.Tensor], pred_object_pcd: torch.Tensor | list[torch.Tensor], pred_object_normals: torch.Tensor | list[torch.Tensor], valid_mask: torch.Tensor | list[torch.Tensor] | None) -> torch.Tensor:
    if isinstance(pred_hand_pcd, list) or isinstance(pred_object_pcd, list) or isinstance(pred_object_normals, list):
        if isinstance(pred_hand_pcd, list):
            hand_list = pred_hand_pcd
        elif pred_hand_pcd.ndim == 4:
            hand_list = [pred_hand_pcd[i] for i in range(pred_hand_pcd.shape[0])]
        else:
            hand_list = [pred_hand_pcd]
        object_list = pred_object_pcd if isinstance(pred_object_pcd, list) else [pred_object_pcd[i] for i in range(pred_object_pcd.shape[0])]
        normal_list = pred_object_normals if isinstance(pred_object_normals, list) else [pred_object_normals[i] for i in range(pred_object_normals.shape[0])]
        if isinstance(valid_mask, list):
            masks = valid_mask
        elif isinstance(valid_mask, torch.Tensor):
            masks = [valid_mask[i] for i in range(valid_mask.shape[0])]
        else:
            masks = [None] * len(hand_list)
        losses = [penetration_loss(h, o, n, m) for h, o, n, m in zip(hand_list, object_list, normal_list, masks)]
        return torch.stack(losses).mean()

    if pred_hand_pcd.ndim == 3:
        pred_hand_pcd = pred_hand_pcd.unsqueeze(0)
        pred_object_pcd = pred_object_pcd.unsqueeze(0)
        pred_object_normals = pred_object_normals.unsqueeze(0)
        valid_mask = None if valid_mask is None else valid_mask.unsqueeze(0)

    B, T, V, _ = pred_hand_pcd.shape
    M = pred_object_pcd.shape[2]
    hand = pred_hand_pcd.reshape(B * T, V, 3)
    obj = pred_object_pcd.reshape(B * T, M, 3)
    normals = pred_object_normals.reshape(B * T, M, 3)
    dists = torch.cdist(hand, obj)
    min_dists, min_idx = torch.min(dists, dim=-1)
    gather_idx = min_idx.unsqueeze(-1).expand(-1, -1, 3)
    nearest_obj = torch.gather(obj, 1, gather_idx)
    nearest_normals = torch.gather(normals, 1, gather_idx)
    signed = min_dists * torch.sign(((hand - nearest_obj) * nearest_normals).sum(dim=-1))
    per_frame = F.relu(-signed).mean(dim=-1).reshape(B, T)
    return _masked_mean(per_frame, valid_mask)


@dataclass
class PIOMLossWeights:
    lambda_object_pc: float = 1.0
    lambda_hand_pc: float = 1.0
    lambda_joint_angle: float = 1.0
    lambda_rec: float = 1.0
    lambda_smooth: float = 1.0
    lambda_pene: float = 1.0


class PIOMLoss(nn.Module):
    def __init__(self, weights: PIOMLossWeights | None = None):
        super().__init__()
        self.weights = weights or PIOMLossWeights()

    def forward(self, pred: dict[str, torch.Tensor], batch: dict[str, object]) -> dict[str, torch.Tensor | list[torch.Tensor]]:
        pred_cam_T_wrist = pred['cam_T_wrist']
        pred_mano_pose = pred['mano_pose']
        pred_cam_T_object = pred['cam_T_object']

        target_mano_pose = batch['target_mano_pose']
        target_hand_pcd = batch['target_hand_pcd']
        target_object_pcd = batch['target_object_pcd']
        target_hand_valid = batch['target_hand_valid_mask']
        target_object_valid = batch['target_object_valid_mask']

        pred_hand_pcd = reconstruct_hand_pcd(pred_cam_T_wrist, pred_mano_pose, batch['target_mano_shape'])
        pred_object_pcd, pred_object_normals = reconstruct_object_pcd_and_normals(pred_cam_T_object, batch['object_mesh_path'])

        if isinstance(target_object_pcd, list):
            object_pc_loss = _sequence_l2_ragged(pred_object_pcd, target_object_pcd, target_object_valid)
        else:
            object_pc_loss = _sequence_l2(pred_object_pcd, target_object_pcd, target_object_valid)
        hand_pc_loss = _sequence_l2(pred_hand_pcd, target_hand_pcd, target_hand_valid)
        joint_angle_loss = _masked_mean((pred_mano_pose[..., 3:] - target_mano_pose[..., 3:]).pow(2).sum(dim=-1), target_hand_valid)

        rec_loss = (
            self.weights.lambda_object_pc * object_pc_loss +
            self.weights.lambda_hand_pc * hand_pc_loss +
            self.weights.lambda_joint_angle * joint_angle_loss
        )
        smooth_loss = _rotation_velocity_penalty(pred_cam_T_wrist, target_hand_valid) + _rotation_velocity_penalty(pred_cam_T_object, target_object_valid)
        pene_mask = target_hand_valid & target_object_valid
        pene_loss = penetration_loss(pred_hand_pcd, pred_object_pcd, pred_object_normals, pene_mask)
        total = (
            self.weights.lambda_rec * rec_loss +
            self.weights.lambda_smooth * smooth_loss +
            self.weights.lambda_pene * pene_loss
        )
        return {
            'total': total,
            'rec': rec_loss,
            'rec_object_pc': object_pc_loss,
            'rec_hand_pc': hand_pc_loss,
            'rec_joint_angle': joint_angle_loss,
            'smooth': smooth_loss,
            'penetration': pene_loss,
            'pred_hand_pcd': pred_hand_pcd,
            'pred_object_pcd': pred_object_pcd,
        }
