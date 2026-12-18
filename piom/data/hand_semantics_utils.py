#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from piom.geometry.reconstruction import reconstruct_hand_joints, reconstruct_hand_pcd


HAND_SEMANTICS_CHOICES = ("stored", "mano_reconstructed")


def resolve_hand_targets(
    *,
    cam_T_wrist: np.ndarray,
    mano_pose: np.ndarray,
    mano_shape: np.ndarray,
    hand_joints_3d: np.ndarray,
    hand_pcd: np.ndarray,
    hand_valid_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    valid = np.asarray(hand_valid_mask, dtype=bool)
    joints_out = np.asarray(hand_joints_3d, dtype=np.float32).copy()
    pcd_out = np.asarray(hand_pcd, dtype=np.float32).copy()
    if valid.sum() == 0:
        return joints_out, pcd_out

    cam_T_valid = torch.from_numpy(np.asarray(cam_T_wrist[valid], dtype=np.float32))
    pose_valid = torch.from_numpy(np.asarray(mano_pose[valid], dtype=np.float32))
    shape_np = np.asarray(mano_shape, dtype=np.float32)
    if shape_np.ndim == 1:
        shape_valid_np = np.repeat(shape_np[None, :], int(valid.sum()), axis=0)[None, ...]
    else:
        shape_valid_np = np.asarray(shape_np[valid], dtype=np.float32)[None, ...]
    shape_valid = torch.from_numpy(shape_valid_np)

    with torch.no_grad():
        recon_joints = reconstruct_hand_joints(cam_T_valid, pose_valid, shape_valid).cpu().numpy()
        recon_pcd = reconstruct_hand_pcd(cam_T_valid, pose_valid, shape_valid).cpu().numpy()

    joints_out[valid] = recon_joints.astype(np.float32)
    pcd_out[valid] = recon_pcd.astype(np.float32)
    return joints_out, pcd_out


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
