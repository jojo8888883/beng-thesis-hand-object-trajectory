#!/usr/bin/env python3
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch
import torch.nn as nn
from pytorch3d.ops import ball_query, sample_farthest_points
from pytorch3d.transforms import axis_angle_to_matrix, matrix_to_axis_angle


@dataclass
class PIOMModelConfig:
    hand_num_tokens: int = 32
    object_num_tokens: int = 32
    token_dim: int = 128
    radius: float = 0.05
    nsample: int = 32
    cross_heads: int = 4
    pgca_heads: int = 4
    pgca_ffn_dim: int = 256
    temporal_dim: int = 256
    temporal_layers: int = 4
    temporal_heads: int = 4
    temporal_ffn_dim: int = 512
    dropout: float = 0.1
    max_seq_len: int = 120
    hand_translation_scale: float = 1000.0


class TokenPointNetEncoder(nn.Module):
    def __init__(self, max_tokens: int, token_dim: int, radius: float, nsample: int):
        super().__init__()
        self.max_tokens = max_tokens
        self.token_dim = token_dim
        self.radius = radius
        self.nsample = nsample
        self.local_conv1 = nn.Conv2d(6, 64, kernel_size=1, bias=False)
        self.local_conv2 = nn.Conv2d(64, 128, kernel_size=1, bias=False)
        self.local_conv3 = nn.Conv2d(128, token_dim, kernel_size=1, bias=False)
        self.local_bn1 = nn.BatchNorm2d(64)
        self.local_bn2 = nn.BatchNorm2d(128)
        self.local_bn3 = nn.BatchNorm2d(token_dim)

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        squeeze_batch = False
        if points.ndim == 2:
            points = points.unsqueeze(0)
            squeeze_batch = True
        if points.ndim != 3 or points.shape[-1] != 3:
            raise ValueError(f'expected points [B,N,3] or [N,3], got {tuple(points.shape)}')
        B, N, _ = points.shape
        K = min(self.max_tokens, N)
        S = min(self.nsample, N)
        centers, _ = sample_farthest_points(points, K=K, random_start_point=False)
        _, idx, nn_points = ball_query(centers, points, K=S, radius=self.radius, return_nn=True)
        center_exp = centers.unsqueeze(2).expand(-1, -1, S, -1)
        if idx is not None:
            invalid = idx.lt(0).unsqueeze(-1)
            nn_points = torch.where(invalid, center_exp, nn_points)
        features = torch.cat([nn_points, nn_points - center_exp], dim=-1)
        features = features.permute(0, 3, 1, 2).contiguous()
        features = torch.relu(self.local_bn1(self.local_conv1(features)))
        features = torch.relu(self.local_bn2(self.local_conv2(features)))
        features = self.local_bn3(self.local_conv3(features))
        tokens = torch.max(features, dim=-1).values.permute(0, 2, 1).contiguous()
        if K < self.max_tokens:
            pad = torch.zeros((B, self.max_tokens - K, self.token_dim), device=tokens.device, dtype=tokens.dtype)
            tokens = torch.cat([tokens, pad], dim=1)
        return tokens.squeeze(0) if squeeze_batch else tokens


class PoseProjection(nn.Module):
    def __init__(self, input_dim: int, token_dim: int):
        super().__init__()
        self.proj = nn.Linear(input_dim, token_dim)
        self.norm = nn.LayerNorm(token_dim)

    def forward(self, pose: torch.Tensor) -> torch.Tensor:
        return self.norm(self.proj(pose)).unsqueeze(2)


class CrossAttentionBlock(nn.Module):
    def __init__(self, token_dim: int, num_heads: int, dropout: float):
        super().__init__()
        self.h2o = nn.MultiheadAttention(token_dim, num_heads, dropout=dropout, batch_first=True)
        self.o2h = nn.MultiheadAttention(token_dim, num_heads, dropout=dropout, batch_first=True)
        self.h_norm = nn.LayerNorm(token_dim)
        self.o_norm = nn.LayerNorm(token_dim)

    def forward(self, hand_tokens: torch.Tensor, object_tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, K_h, d = hand_tokens.shape
        K_o = object_tokens.shape[2]
        hand_flat = hand_tokens.reshape(B * T, K_h, d)
        obj_flat = object_tokens.reshape(B * T, K_o, d)
        h2o_out, _ = self.h2o(hand_flat, obj_flat, obj_flat, need_weights=False)
        o2h_out, _ = self.o2h(obj_flat, hand_flat, hand_flat, need_weights=False)
        hand_flat = self.h_norm(hand_flat + h2o_out)
        obj_flat = self.o_norm(obj_flat + o2h_out)
        return hand_flat.reshape(B, T, K_h, d), obj_flat.reshape(B, T, K_o, d)


class PGCABlock(nn.Module):
    def __init__(self, token_dim: int, num_heads: int, dim_feedforward: int, dropout: float):
        super().__init__()
        self.attn = nn.MultiheadAttention(token_dim, num_heads, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(token_dim, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, token_dim),
            nn.Dropout(dropout),
        )
        self.norm1 = nn.LayerNorm(token_dim)
        self.norm2 = nn.LayerNorm(token_dim)

    def forward(self, frame_tokens: torch.Tensor) -> torch.Tensor:
        B, T, K_total, d = frame_tokens.shape
        flat = frame_tokens.reshape(B * T, K_total, d)
        attn_out, _ = self.attn(flat, flat, flat, need_weights=False)
        flat = self.norm1(flat + attn_out)
        flat = self.norm2(flat + self.ffn(flat))
        return flat.reshape(B, T, K_total, d)


class PositionalEncoding(nn.Module):
    def __init__(self, hidden_dim: int, max_len: int):
        super().__init__()
        pe = torch.zeros(max_len, hidden_dim)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, hidden_dim, 2).float() * (-torch.log(torch.tensor(10000.0)) / hidden_dim))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, :x.shape[1]]


class TemporalTransformer(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, num_layers: int, num_heads: int, dim_feedforward: int, dropout: float, max_seq_len: int):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.pos_enc = PositionalEncoding(hidden_dim, max_seq_len)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, x: torch.Tensor, time_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = self.pos_enc(self.input_proj(x))
        key_padding_mask = None if time_mask is None else ~time_mask.bool()
        x = self.encoder(x, src_key_padding_mask=key_padding_mask)
        return self.norm(x)


class PIOMModel(nn.Module):
    pose_feature_dim = 57
    hand_output_dim = 51
    object_output_dim = 6

    def __init__(self, config: PIOMModelConfig | None = None):
        super().__init__()
        self.config = config or PIOMModelConfig()
        max_tokens = max(self.config.hand_num_tokens, self.config.object_num_tokens)
        self.geometry_encoder = TokenPointNetEncoder(max_tokens=max_tokens, token_dim=self.config.token_dim, radius=self.config.radius, nsample=self.config.nsample)
        self.pose_projection = PoseProjection(self.pose_feature_dim, self.config.token_dim)
        self.cross_attention = CrossAttentionBlock(self.config.token_dim, self.config.cross_heads, self.config.dropout)
        self.pgca = PGCABlock(self.config.token_dim, self.config.pgca_heads, self.config.pgca_ffn_dim, self.config.dropout)
        frame_token_count = self.config.hand_num_tokens + self.config.object_num_tokens + 1
        self.temporal = TemporalTransformer(frame_token_count * self.config.token_dim, self.config.temporal_dim, self.config.temporal_layers, self.config.temporal_heads, self.config.temporal_ffn_dim, self.config.dropout, self.config.max_seq_len)
        self.hand_head = nn.Sequential(
            nn.LayerNorm(self.config.temporal_dim),
            nn.Linear(self.config.temporal_dim, self.config.temporal_dim),
            nn.GELU(),
            nn.Linear(self.config.temporal_dim, self.hand_output_dim),
        )
        self.object_head = nn.Sequential(
            nn.LayerNorm(self.config.temporal_dim),
            nn.Linear(self.config.temporal_dim, self.config.temporal_dim),
            nn.GELU(),
            nn.Linear(self.config.temporal_dim, self.object_output_dim),
        )
        self._init_refinement_heads()

    def _init_refinement_heads(self) -> None:
        hand_last = self.hand_head[-1]
        object_last = self.object_head[-1]
        nn.init.zeros_(hand_last.weight)
        nn.init.zeros_(hand_last.bias)
        nn.init.zeros_(object_last.weight)
        nn.init.zeros_(object_last.bias)

    @staticmethod
    def _rotvec_trans_to_transform(rotvec: torch.Tensor, trans: torch.Tensor) -> torch.Tensor:
        cam_T = torch.eye(4, device=rotvec.device, dtype=rotvec.dtype).view(1, 1, 4, 4).expand(*rotvec.shape[:2], 4, 4).clone()
        cam_T[..., :3, :3] = axis_angle_to_matrix(rotvec)
        cam_T[..., :3, 3] = trans
        return cam_T

    @staticmethod
    def _pose_features(cam_T_wrist: torch.Tensor, mano_pose: torch.Tensor, cam_T_object: torch.Tensor, hand_translation_scale: float) -> torch.Tensor:
        wrist_rotvec = matrix_to_axis_angle(cam_T_wrist[..., :3, :3])
        wrist_trans = cam_T_wrist[..., :3, 3] * hand_translation_scale
        obj_rotvec = matrix_to_axis_angle(cam_T_object[..., :3, :3])
        obj_trans = cam_T_object[..., :3, 3]
        return torch.cat([wrist_rotvec, wrist_trans, mano_pose[..., 3:], obj_rotvec, obj_trans], dim=-1)

    def _encode_sequence_points(self, points: torch.Tensor | list[torch.Tensor], keep_tokens: int) -> torch.Tensor:
        if isinstance(points, list):
            seq_tokens = []
            max_len = max(int(seq.shape[0]) for seq in points)
            for seq in points:
                encoded = self.geometry_encoder(seq)
                encoded = encoded[:, :keep_tokens, :]
                cur_len = int(encoded.shape[0])
                if cur_len < max_len:
                    pad = torch.zeros((max_len - cur_len, keep_tokens, self.config.token_dim), device=encoded.device, dtype=encoded.dtype)
                    encoded = torch.cat([encoded, pad], dim=0)
                seq_tokens.append(encoded)
            return torch.stack(seq_tokens, dim=0)
        if points.ndim == 3:
            points = points.unsqueeze(0)
        B, T, N, _ = points.shape
        encoded = self.geometry_encoder(points.reshape(B * T, N, 3))
        encoded = encoded[:, :keep_tokens, :]
        return encoded.reshape(B, T, keep_tokens, self.config.token_dim)

    def forward(self, batch: dict[str, object]) -> dict[str, torch.Tensor]:
        input_cam_T_wrist = batch['input_cam_T_wrist']
        input_mano_pose = batch['input_mano_pose']
        input_cam_T_object = batch['input_cam_T_object']
        hand_tokens = self._encode_sequence_points(batch['input_hand_pcd'], self.config.hand_num_tokens)
        object_tokens = self._encode_sequence_points(batch['input_object_pcd'], self.config.object_num_tokens)
        pose_features = self._pose_features(input_cam_T_wrist, input_mano_pose, input_cam_T_object, self.config.hand_translation_scale)
        pose_token = self.pose_projection(pose_features)
        hand_tokens, object_tokens = self.cross_attention(hand_tokens, object_tokens)
        frame_tokens = self.pgca(torch.cat([hand_tokens, object_tokens, pose_token], dim=2))
        B, T = frame_tokens.shape[:2]
        temporal_in = frame_tokens.reshape(B, T, -1)
        temporal_out = self.temporal(temporal_in, batch.get('time_mask'))
        hand_delta = self.hand_head(temporal_out)
        object_delta = self.object_head(temporal_out)

        input_wrist_rotvec = matrix_to_axis_angle(input_cam_T_wrist[..., :3, :3])
        input_wrist_trans_model = input_cam_T_wrist[..., :3, 3] * self.config.hand_translation_scale
        input_object_rotvec = matrix_to_axis_angle(input_cam_T_object[..., :3, :3])
        input_object_trans = input_cam_T_object[..., :3, 3]

        wrist_rotvec = input_wrist_rotvec + hand_delta[..., :3]
        wrist_trans = (input_wrist_trans_model + hand_delta[..., 3:6]) / self.config.hand_translation_scale
        hand_joints = input_mano_pose[..., 3:] + hand_delta[..., 6:]
        object_rotvec = input_object_rotvec + object_delta[..., :3]
        object_trans = input_object_trans + object_delta[..., 3:6]
        return {
            'cam_T_wrist': self._rotvec_trans_to_transform(wrist_rotvec, wrist_trans),
            'mano_pose': torch.cat([wrist_rotvec, hand_joints], dim=-1),
            'cam_T_object': self._rotvec_trans_to_transform(object_rotvec, object_trans),
            'hand_latent': temporal_out,
        }
