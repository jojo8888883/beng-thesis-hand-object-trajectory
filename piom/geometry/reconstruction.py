#!/usr/bin/env python3
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Iterable
import importlib
import sys

import numpy as np
import torch
from pytorch3d.transforms import matrix_to_axis_angle

DEFAULT_MANO_MODELS_ROOT = Path('./assets/mano_v1_2/models')
DEFAULT_DEXYCB_TOOLKIT_ROOT = Path('./_DATA/paper_repro/dexycb/toolkit/dex-ycb-toolkit')


def _as_batch_transform(cam_T: torch.Tensor) -> tuple[torch.Tensor, bool]:
    if cam_T.ndim == 3:
        return cam_T.unsqueeze(0), True
    if cam_T.ndim == 4:
        return cam_T, False
    raise ValueError(f'expected cam_T with ndim=3 or 4, got shape={tuple(cam_T.shape)}')


def _normalize_object_paths(object_mesh_path: str | Path | Iterable[str | Path], batch_size: int) -> list[str]:
    if isinstance(object_mesh_path, (str, Path)):
        return [str(object_mesh_path)] * batch_size
    paths = [str(p) for p in object_mesh_path]
    if len(paths) != batch_size:
        raise ValueError(f'object mesh path count mismatch: {len(paths)} vs batch {batch_size}')
    return paths


def _broadcast_mano_shape(mano_shape: torch.Tensor, target_prefix: tuple[int, ...]) -> torch.Tensor:
    if mano_shape.shape[-1] != 10:
        raise ValueError(f'expected mano_shape[...,10], got {tuple(mano_shape.shape)}')
    if mano_shape.ndim == len(target_prefix) + 1 and tuple(mano_shape.shape[:-1]) == target_prefix:
        return mano_shape
    if mano_shape.ndim == 1:
        view_shape = (1,) * len(target_prefix) + (10,)
        return mano_shape.view(*view_shape).expand(*target_prefix, 10)
    if len(target_prefix) == 2 and mano_shape.ndim == 2 and mano_shape.shape[0] == target_prefix[0]:
        return mano_shape[:, None, :].expand(target_prefix[0], target_prefix[1], 10)
    if len(target_prefix) == 1 and mano_shape.ndim == 2 and mano_shape.shape[0] == target_prefix[0]:
        return mano_shape
    raise ValueError(f'cannot broadcast mano_shape {tuple(mano_shape.shape)} to target prefix {target_prefix}')


@lru_cache(maxsize=1)
def get_mano_layer(mano_models_root: str = str(DEFAULT_MANO_MODELS_ROOT), toolkit_root: str = str(DEFAULT_DEXYCB_TOOLKIT_ROOT)):
    if toolkit_root not in sys.path:
        sys.path.insert(0, toolkit_root)
    manopth_root = str(Path(toolkit_root) / 'manopth')
    if manopth_root not in sys.path:
        sys.path.insert(0, manopth_root)
    ManoLayer = importlib.import_module('manopth.manolayer').ManoLayer
    return ManoLayer(
        flat_hand_mean=False,
        ncomps=45,
        side='right',
        mano_root=mano_models_root,
        use_pca=True,
    )


@lru_cache(maxsize=128)
def _load_object_mesh_cpu(object_mesh_path: str) -> tuple[torch.Tensor, torch.Tensor]:
    verts: list[list[float]] = []
    faces: list[tuple[int, int, int]] = []
    with open(object_mesh_path, 'r', encoding='utf-8', errors='ignore') as fh:
        for line in fh:
            if line.startswith('v '):
                _, x, y, z = line.strip().split()[:4]
                verts.append([float(x), float(y), float(z)])
            elif line.startswith('f '):
                tokens = line.strip().split()[1:]
                idxs = []
                for token in tokens:
                    head = token.split('/')[0]
                    if head:
                        idxs.append(int(head) - 1)
                for i in range(1, len(idxs) - 1):
                    faces.append((idxs[0], idxs[i], idxs[i + 1]))
    if not verts:
        raise RuntimeError(f'no vertices parsed from obj: {object_mesh_path}')
    verts_np = np.asarray(verts, dtype=np.float32)
    normals_np = np.zeros_like(verts_np)
    if faces:
        faces_np = np.asarray(faces, dtype=np.int64)
        tri = verts_np[faces_np]
        face_normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        for f_idx, face in enumerate(faces_np):
            normals_np[face] += face_normals[f_idx]
        norm = np.linalg.norm(normals_np, axis=1, keepdims=True)
        valid = norm.squeeze(-1) > 1e-12
        normals_np[valid] = normals_np[valid] / norm[valid]
    return torch.from_numpy(verts_np), torch.from_numpy(normals_np.astype(np.float32))


def decompose_transform(cam_T: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return matrix_to_axis_angle(cam_T[..., :3, :3]), cam_T[..., :3, 3]


def reconstruct_hand_state(cam_T_wrist: torch.Tensor, mano_pose: torch.Tensor, mano_shape: torch.Tensor, mano_models_root: str = str(DEFAULT_MANO_MODELS_ROOT), toolkit_root: str = str(DEFAULT_DEXYCB_TOOLKIT_ROOT)) -> tuple[torch.Tensor, torch.Tensor]:
    cam_T_wrist, squeeze_batch = _as_batch_transform(cam_T_wrist)
    if mano_pose.ndim == 2:
        mano_pose = mano_pose.unsqueeze(0)
    if mano_pose.ndim != 3 or mano_pose.shape[-1] != 48:
        raise ValueError(f'expected mano_pose with shape [T,48] or [B,T,48], got {tuple(mano_pose.shape)}')
    if tuple(mano_pose.shape[:2]) != tuple(cam_T_wrist.shape[:2]):
        raise ValueError(f'cam_T_wrist and mano_pose prefix mismatch: {tuple(cam_T_wrist.shape[:2])} vs {tuple(mano_pose.shape[:2])}')

    B, T = cam_T_wrist.shape[:2]
    shape_full = _broadcast_mano_shape(mano_shape, (B, T))
    layer = get_mano_layer(mano_models_root, toolkit_root).to(device=mano_pose.device)
    pose_flat = mano_pose.reshape(B * T, 48)
    shape_flat = shape_full.reshape(B * T, 10)
    transl_mm = cam_T_wrist[..., :3, 3].reshape(B * T, 3) * 1000.0
    verts, joints = layer(pose_flat, shape_flat, transl_mm)
    verts = (verts / 1000.0).reshape(B, T, -1, 3)
    joints = (joints / 1000.0).reshape(B, T, -1, 3)
    if squeeze_batch:
        return verts.squeeze(0), joints.squeeze(0)
    return verts, joints


def reconstruct_hand_pcd(cam_T_wrist: torch.Tensor, mano_pose: torch.Tensor, mano_shape: torch.Tensor, mano_models_root: str = str(DEFAULT_MANO_MODELS_ROOT), toolkit_root: str = str(DEFAULT_DEXYCB_TOOLKIT_ROOT)) -> torch.Tensor:
    verts, _ = reconstruct_hand_state(cam_T_wrist, mano_pose, mano_shape, mano_models_root=mano_models_root, toolkit_root=toolkit_root)
    return verts


def reconstruct_hand_joints(cam_T_wrist: torch.Tensor, mano_pose: torch.Tensor, mano_shape: torch.Tensor, mano_models_root: str = str(DEFAULT_MANO_MODELS_ROOT), toolkit_root: str = str(DEFAULT_DEXYCB_TOOLKIT_ROOT)) -> torch.Tensor:
    _, joints = reconstruct_hand_state(cam_T_wrist, mano_pose, mano_shape, mano_models_root=mano_models_root, toolkit_root=toolkit_root)
    return joints


def reconstruct_object_pcd_and_normals(cam_T_object: torch.Tensor, object_mesh_path: str | Path | Iterable[str | Path]) -> tuple[torch.Tensor | list[torch.Tensor], torch.Tensor | list[torch.Tensor]]:
    cam_T_object, squeeze_batch = _as_batch_transform(cam_T_object)
    batch_size = cam_T_object.shape[0]
    paths = _normalize_object_paths(object_mesh_path, batch_size)
    pcds: list[torch.Tensor] = []
    normals: list[torch.Tensor] = []

    for b, path in enumerate(paths):
        verts_cpu, normals_cpu = _load_object_mesh_cpu(path)
        verts = verts_cpu.to(device=cam_T_object.device, dtype=cam_T_object.dtype)
        norms = normals_cpu.to(device=cam_T_object.device, dtype=cam_T_object.dtype)
        R = cam_T_object[b, :, :3, :3]
        t = cam_T_object[b, :, :3, 3]
        pcds.append(torch.einsum('tij,pj->tpi', R, verts) + t[:, None, :])
        normals.append(torch.einsum('tij,pj->tpi', R, norms))

    same_shape = all(tuple(x.shape) == tuple(pcds[0].shape) for x in pcds)
    if same_shape:
        pcd_out = torch.stack(pcds, dim=0)
        normal_out = torch.stack(normals, dim=0)
        if squeeze_batch:
            return pcd_out.squeeze(0), normal_out.squeeze(0)
        return pcd_out, normal_out
    if squeeze_batch:
        return pcds[0], normals[0]
    return pcds, normals
