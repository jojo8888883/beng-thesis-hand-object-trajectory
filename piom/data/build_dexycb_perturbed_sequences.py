#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import torch

from piom.geometry.reconstruction import reconstruct_hand_pcd, reconstruct_object_pcd_and_normals


DEFAULT_GT_ROOT = Path('./_DATA/paper_repro/dexycb/derived/piom_training_data/gt_sequences')
DEFAULT_SPLIT_INDEX = Path('./_DATA/paper_repro/dexycb/derived/piom_training_data/splits/official_split_index.json')
DEFAULT_OUTPUT_ROOT = Path('./_DATA/paper_repro/dexycb/derived/piom_training_data/perturbed_sequences')
DEFAULT_LOWHAND_PROTOTYPE_BANK = Path('./_DATA/paper_repro/dexycb/derived/audits/piom_lowhand_s0_train_prototype_bank.json')
OFFICIAL_SPLIT_NAMES = tuple(f'{setup}_{split}' for setup in ('s0', 's1', 's2', 's3') for split in ('train', 'val', 'test'))

# `pinned_v1` preserves the repository's previously used perturbation magnitudes.
# Later presets are audit-driven descendants that progressively try to match the
# currently measured parsed-side error regime on subject-01 full coverage.
# They are not claims of paper-perfect perturbation design; they are reproducible,
# pinned steps away from clearly mismatched synthetic corruption.
PERTURBATION_PRESETS = {
    'pinned_v1': {
        'high_gaussian': {
            'obj_rot_strength': 0.1,
            'obj_trans_strength': 0.02,
            'hand_rot_strength': 0.1,
            'hand_trans_strength': 0.02,
        },
        'hand_away_bias': {
            'obj_gaussian_rot_strength': 0.05,
            'obj_gaussian_trans_strength': 0.004,
            'hand_gaussian_rot_strength': 0.01,
            'hand_gaussian_trans_strength': 0.004,
            'bias_magnitude': 0.2,
            'bias_target': 'hand',
            'apply_all': True,
            'frame_ratio': 0.5,
        },
        'obj_cumulative_drift': {
            'obj_gaussian_rot_strength': 0.05,
            'obj_gaussian_trans_strength': 0.004,
            'hand_gaussian_rot_strength': 0.01,
            'hand_gaussian_trans_strength': 0.004,
            'drift_per_frame': 0.002,
            'start_frame': 0,
        },
        'hand_joint_angle_noise': {
            'hand_joint_strength': 0.2,
            'apply_all': True,
            'frame_ratio': 0.5,
        },
    },
    'parsed800_calibrated_v1': {
        'high_gaussian': {
            'obj_rot_strength': 0.9,
            'obj_trans_strength': 0.02,
            'hand_rot_strength': 0.95,
            'hand_trans_strength': 0.0005,
        },
        'hand_away_bias': {
            'obj_gaussian_rot_strength': 0.8,
            'obj_gaussian_trans_strength': 0.008,
            'hand_gaussian_rot_strength': 0.8,
            'hand_gaussian_trans_strength': 0.00025,
            'bias_magnitude': 0.022,
            'bias_target': 'object',
            'apply_all': True,
            'frame_ratio': 1.0,
        },
        'obj_cumulative_drift': {
            'obj_gaussian_rot_strength': 0.8,
            'obj_gaussian_trans_strength': 0.006,
            'hand_gaussian_rot_strength': 0.8,
            'hand_gaussian_trans_strength': 0.00025,
            'drift_per_frame': 0.0006,
            'start_frame': 0,
        },
        'hand_joint_angle_noise': {
            'hand_joint_strength': 0.55,
            'apply_all': True,
            'frame_ratio': 1.0,
        },
    },
    'parsed800_temporal_v2': {
        'high_gaussian': {
            'obj_rot_strength': 0.9,
            'obj_trans_strength': 0.02,
            'hand_rot_strength': 0.95,
            'hand_trans_strength': 0.0005,
            'obj_rot_persistent': True,
            'obj_rot_jitter_scale': 0.05,
            'obj_rot_drift_scale': 0.8,
            'obj_trans_persistent': True,
            'obj_trans_jitter_scale': 0.05,
            'obj_trans_drift_scale': 0.8,
            'hand_rot_persistent': True,
            'hand_rot_jitter_scale': 0.05,
            'hand_rot_drift_scale': 0.8,
            'hand_trans_persistent': True,
            'hand_trans_jitter_scale': 0.05,
            'hand_trans_drift_scale': 0.2,
        },
        'hand_away_bias': {
            'obj_gaussian_rot_strength': 0.8,
            'obj_gaussian_trans_strength': 0.008,
            'hand_gaussian_rot_strength': 0.8,
            'hand_gaussian_trans_strength': 0.00025,
            'obj_rot_persistent': True,
            'obj_rot_jitter_scale': 0.05,
            'obj_rot_drift_scale': 0.6,
            'obj_trans_persistent': True,
            'obj_trans_jitter_scale': 0.05,
            'obj_trans_drift_scale': 0.4,
            'hand_rot_persistent': True,
            'hand_rot_jitter_scale': 0.05,
            'hand_rot_drift_scale': 0.6,
            'hand_trans_persistent': True,
            'hand_trans_jitter_scale': 0.05,
            'hand_trans_drift_scale': 0.2,
            'bias_magnitude': 0.022,
            'bias_target': 'object',
            'apply_all': True,
            'frame_ratio': 1.0,
        },
        'obj_cumulative_drift': {
            'obj_gaussian_rot_strength': 0.8,
            'obj_gaussian_trans_strength': 0.006,
            'hand_gaussian_rot_strength': 0.8,
            'hand_gaussian_trans_strength': 0.00025,
            'obj_rot_persistent': True,
            'obj_rot_jitter_scale': 0.05,
            'obj_rot_drift_scale': 0.6,
            'obj_trans_persistent': True,
            'obj_trans_jitter_scale': 0.05,
            'obj_trans_drift_scale': 0.4,
            'hand_rot_persistent': True,
            'hand_rot_jitter_scale': 0.05,
            'hand_rot_drift_scale': 0.6,
            'hand_trans_persistent': True,
            'hand_trans_jitter_scale': 0.05,
            'hand_trans_drift_scale': 0.2,
            'drift_per_frame': 0.0006,
            'start_frame': 0,
        },
        'hand_joint_angle_noise': {
            'hand_joint_strength': 0.55,
            'apply_all': True,
            'frame_ratio': 1.0,
            'persistent': True,
            'jitter_scale': 0.05,
            'drift_scale': 0.5,
        },
    },
    'parsed800_objectcov_v3': {
        'high_gaussian': {
            'obj_rot_strength': 2.35,
            'obj_trans_strength': 0.038,
            'hand_rot_strength': 0.95,
            'hand_trans_strength': 0.0005,
            'obj_rot_persistent': True,
            'obj_rot_jitter_scale': 0.05,
            'obj_rot_drift_scale': 0.8,
            'obj_trans_persistent': True,
            'obj_trans_jitter_scale': 0.05,
            'obj_trans_drift_scale': 0.8,
            'hand_rot_persistent': True,
            'hand_rot_jitter_scale': 0.05,
            'hand_rot_drift_scale': 0.8,
            'hand_trans_persistent': True,
            'hand_trans_jitter_scale': 0.05,
            'hand_trans_drift_scale': 0.2,
        },
        'hand_away_bias': {
            'obj_gaussian_rot_strength': 2.1,
            'obj_gaussian_trans_strength': 0.015,
            'hand_gaussian_rot_strength': 0.8,
            'hand_gaussian_trans_strength': 0.00025,
            'obj_rot_persistent': True,
            'obj_rot_jitter_scale': 0.05,
            'obj_rot_drift_scale': 0.6,
            'obj_trans_persistent': True,
            'obj_trans_jitter_scale': 0.05,
            'obj_trans_drift_scale': 0.4,
            'hand_rot_persistent': True,
            'hand_rot_jitter_scale': 0.05,
            'hand_rot_drift_scale': 0.6,
            'hand_trans_persistent': True,
            'hand_trans_jitter_scale': 0.05,
            'hand_trans_drift_scale': 0.2,
            'bias_magnitude': 0.042,
            'bias_target': 'object',
            'apply_all': True,
            'frame_ratio': 1.0,
        },
        'obj_cumulative_drift': {
            'obj_gaussian_rot_strength': 2.1,
            'obj_gaussian_trans_strength': 0.011,
            'hand_gaussian_rot_strength': 0.8,
            'hand_gaussian_trans_strength': 0.00025,
            'obj_rot_persistent': True,
            'obj_rot_jitter_scale': 0.05,
            'obj_rot_drift_scale': 0.6,
            'obj_trans_persistent': True,
            'obj_trans_jitter_scale': 0.05,
            'obj_trans_drift_scale': 0.4,
            'hand_rot_persistent': True,
            'hand_rot_jitter_scale': 0.05,
            'hand_rot_drift_scale': 0.6,
            'hand_trans_persistent': True,
            'hand_trans_jitter_scale': 0.05,
            'hand_trans_drift_scale': 0.2,
            'drift_per_frame': 0.0011,
            'start_frame': 0,
        },
        'hand_joint_angle_noise': {
            'hand_joint_strength': 0.55,
            'apply_all': True,
            'frame_ratio': 1.0,
            'persistent': True,
            'jitter_scale': 0.05,
            'drift_scale': 0.5,
        },
    },
    'parsed800_coupled_v4': {
        'high_gaussian': {
            'obj_rot_strength': 2.35,
            'obj_trans_strength': 0.038,
            'hand_rot_strength': 0.95,
            'hand_trans_strength': 0.0005,
            'obj_rot_persistent': True,
            'obj_rot_jitter_scale': 0.05,
            'obj_rot_drift_scale': 0.8,
            'obj_trans_persistent': True,
            'obj_trans_jitter_scale': 0.05,
            'obj_trans_drift_scale': 0.8,
            'hand_rot_persistent': True,
            'hand_rot_jitter_scale': 0.05,
            'hand_rot_drift_scale': 0.8,
            'hand_trans_persistent': True,
            'hand_trans_jitter_scale': 0.05,
            'hand_trans_drift_scale': 0.2,
            'hand_joint_strength': 0.55,
            'hand_joint_apply_all': True,
            'hand_joint_frame_ratio': 1.0,
            'hand_joint_persistent': True,
            'hand_joint_jitter_scale': 0.05,
            'hand_joint_drift_scale': 0.5,
        },
        'hand_away_bias': {
            'obj_gaussian_rot_strength': 2.1,
            'obj_gaussian_trans_strength': 0.015,
            'hand_gaussian_rot_strength': 0.8,
            'hand_gaussian_trans_strength': 0.00025,
            'obj_rot_persistent': True,
            'obj_rot_jitter_scale': 0.05,
            'obj_rot_drift_scale': 0.6,
            'obj_trans_persistent': True,
            'obj_trans_jitter_scale': 0.05,
            'obj_trans_drift_scale': 0.4,
            'hand_rot_persistent': True,
            'hand_rot_jitter_scale': 0.05,
            'hand_rot_drift_scale': 0.6,
            'hand_trans_persistent': True,
            'hand_trans_jitter_scale': 0.05,
            'hand_trans_drift_scale': 0.2,
            'bias_magnitude': 0.042,
            'bias_target': 'object',
            'apply_all': True,
            'frame_ratio': 1.0,
            'hand_joint_strength': 0.55,
            'hand_joint_apply_all': True,
            'hand_joint_frame_ratio': 1.0,
            'hand_joint_persistent': True,
            'hand_joint_jitter_scale': 0.05,
            'hand_joint_drift_scale': 0.5,
        },
        'obj_cumulative_drift': {
            'obj_gaussian_rot_strength': 2.1,
            'obj_gaussian_trans_strength': 0.011,
            'hand_gaussian_rot_strength': 0.8,
            'hand_gaussian_trans_strength': 0.00025,
            'obj_rot_persistent': True,
            'obj_rot_jitter_scale': 0.05,
            'obj_rot_drift_scale': 0.6,
            'obj_trans_persistent': True,
            'obj_trans_jitter_scale': 0.05,
            'obj_trans_drift_scale': 0.4,
            'hand_rot_persistent': True,
            'hand_rot_jitter_scale': 0.05,
            'hand_rot_drift_scale': 0.6,
            'hand_trans_persistent': True,
            'hand_trans_jitter_scale': 0.05,
            'hand_trans_drift_scale': 0.2,
            'drift_per_frame': 0.0011,
            'start_frame': 0,
            'hand_joint_strength': 0.55,
            'hand_joint_apply_all': True,
            'hand_joint_frame_ratio': 1.0,
            'hand_joint_persistent': True,
            'hand_joint_jitter_scale': 0.05,
            'hand_joint_drift_scale': 0.5,
        },
        'hand_joint_angle_noise': {
            'hand_joint_strength': 0.55,
            'apply_all': True,
            'frame_ratio': 1.0,
            'persistent': True,
            'jitter_scale': 0.05,
            'drift_scale': 0.5,
        },
    },
    'parsed800_modecenter_v5': {
        'high_gaussian': {
            'obj_rot_strength': 2.35,
            'obj_trans_strength': 0.038,
            'hand_rot_strength': 0.95,
            'hand_trans_strength': 0.0005,
            'obj_rot_persistent': True,
            'obj_rot_jitter_scale': 0.05,
            'obj_rot_drift_scale': 0.8,
            'obj_trans_persistent': True,
            'obj_trans_jitter_scale': 0.05,
            'obj_trans_drift_scale': 0.8,
            'hand_rot_persistent': True,
            'hand_rot_jitter_scale': 0.05,
            'hand_rot_drift_scale': 0.8,
            'hand_trans_persistent': True,
            'hand_trans_jitter_scale': 0.05,
            'hand_trans_drift_scale': 0.2,
            'hand_joint_strength': 0.55,
            'hand_joint_apply_all': True,
            'hand_joint_frame_ratio': 1.0,
            'hand_joint_persistent': True,
            'hand_joint_jitter_scale': 0.05,
            'hand_joint_drift_scale': 0.5,
        },
        'hand_away_bias': {
            'obj_gaussian_rot_strength': 2.1,
            'obj_gaussian_trans_strength': 0.015,
            'hand_gaussian_rot_strength': 0.8,
            'hand_gaussian_trans_strength': 0.00025,
            'obj_rot_persistent': True,
            'obj_rot_jitter_scale': 0.05,
            'obj_rot_drift_scale': 0.6,
            'obj_trans_persistent': True,
            'obj_trans_jitter_scale': 0.05,
            'obj_trans_drift_scale': 0.4,
            'hand_rot_persistent': True,
            'hand_rot_jitter_scale': 0.05,
            'hand_rot_drift_scale': 0.6,
            'hand_trans_persistent': True,
            'hand_trans_jitter_scale': 0.05,
            'hand_trans_drift_scale': 0.2,
            'bias_magnitude': 0.042,
            'bias_target': 'object',
            'apply_all': True,
            'frame_ratio': 1.0,
            'hand_joint_strength': 0.55,
            'hand_joint_apply_all': True,
            'hand_joint_frame_ratio': 1.0,
            'hand_joint_persistent': True,
            'hand_joint_jitter_scale': 0.05,
            'hand_joint_drift_scale': 0.5,
        },
        'obj_cumulative_drift': {
            'obj_gaussian_rot_strength': 0.8,
            'obj_gaussian_trans_strength': 0.006,
            'hand_gaussian_rot_strength': 0.8,
            'hand_gaussian_trans_strength': 0.00025,
            'obj_rot_persistent': True,
            'obj_rot_jitter_scale': 0.05,
            'obj_rot_drift_scale': 0.6,
            'obj_trans_persistent': True,
            'obj_trans_jitter_scale': 0.05,
            'obj_trans_drift_scale': 0.4,
            'hand_rot_persistent': True,
            'hand_rot_jitter_scale': 0.05,
            'hand_rot_drift_scale': 0.6,
            'hand_trans_persistent': True,
            'hand_trans_jitter_scale': 0.05,
            'hand_trans_drift_scale': 0.2,
            'drift_per_frame': 0.0006,
            'start_frame': 0,
            'hand_joint_strength': 0.5,
            'hand_joint_apply_all': True,
            'hand_joint_frame_ratio': 1.0,
            'hand_joint_persistent': True,
            'hand_joint_jitter_scale': 0.05,
            'hand_joint_drift_scale': 0.45,
            'hard_mode_probability': 0.35,
            'hard_obj_gaussian_rot_strength': 2.55,
            'hard_obj_gaussian_trans_strength': 0.0065,
            'hard_obj_rot_drift_scale': 0.75,
            'hard_obj_trans_drift_scale': 0.45,
            'hard_drift_per_frame': 0.0007,
        },
        'hand_joint_angle_noise': {
            'hand_joint_strength': 0.55,
            'apply_all': True,
            'frame_ratio': 1.0,
            'persistent': True,
            'jitter_scale': 0.05,
            'drift_scale': 0.5,
        },
    },
    'parsed800_lowhand_v6': {
        'high_gaussian': {
            'obj_rot_strength': 2.35,
            'obj_trans_strength': 0.038,
            'hand_rot_strength': 0.95,
            'hand_trans_strength': 0.0005,
            'obj_rot_persistent': True,
            'obj_rot_jitter_scale': 0.05,
            'obj_rot_drift_scale': 0.8,
            'obj_trans_persistent': True,
            'obj_trans_jitter_scale': 0.05,
            'obj_trans_drift_scale': 0.8,
            'hand_rot_persistent': True,
            'hand_rot_jitter_scale': 0.05,
            'hand_rot_drift_scale': 0.8,
            'hand_trans_persistent': True,
            'hand_trans_jitter_scale': 0.05,
            'hand_trans_drift_scale': 0.2,
            'hand_joint_strength': 0.55,
            'hand_joint_apply_all': True,
            'hand_joint_frame_ratio': 1.0,
            'hand_joint_persistent': True,
            'hand_joint_jitter_scale': 0.05,
            'hand_joint_drift_scale': 0.5,
        },
        'hand_away_bias': {
            'obj_gaussian_rot_strength': 2.1,
            'obj_gaussian_trans_strength': 0.015,
            'hand_gaussian_rot_strength': 0.8,
            'hand_gaussian_trans_strength': 0.00025,
            'obj_rot_persistent': True,
            'obj_rot_jitter_scale': 0.05,
            'obj_rot_drift_scale': 0.6,
            'obj_trans_persistent': True,
            'obj_trans_jitter_scale': 0.05,
            'obj_trans_drift_scale': 0.4,
            'hand_rot_persistent': True,
            'hand_rot_jitter_scale': 0.05,
            'hand_rot_drift_scale': 0.6,
            'hand_trans_persistent': True,
            'hand_trans_jitter_scale': 0.05,
            'hand_trans_drift_scale': 0.2,
            'bias_magnitude': 0.042,
            'bias_target': 'object',
            'apply_all': True,
            'frame_ratio': 1.0,
            'hand_joint_strength': 0.55,
            'hand_joint_apply_all': True,
            'hand_joint_frame_ratio': 1.0,
            'hand_joint_persistent': True,
            'hand_joint_jitter_scale': 0.05,
            'hand_joint_drift_scale': 0.5,
        },
        'obj_cumulative_drift': {
            'obj_gaussian_rot_strength': 0.8,
            'obj_gaussian_trans_strength': 0.006,
            'hand_gaussian_rot_strength': 0.8,
            'hand_gaussian_trans_strength': 0.00025,
            'obj_rot_persistent': True,
            'obj_rot_jitter_scale': 0.05,
            'obj_rot_drift_scale': 0.6,
            'obj_trans_persistent': True,
            'obj_trans_jitter_scale': 0.05,
            'obj_trans_drift_scale': 0.4,
            'hand_rot_persistent': True,
            'hand_rot_jitter_scale': 0.05,
            'hand_rot_drift_scale': 0.6,
            'hand_trans_persistent': True,
            'hand_trans_jitter_scale': 0.05,
            'hand_trans_drift_scale': 0.2,
            'drift_per_frame': 0.0006,
            'start_frame': 0,
            'hand_joint_strength': 0.5,
            'hand_joint_apply_all': True,
            'hand_joint_frame_ratio': 1.0,
            'hand_joint_persistent': True,
            'hand_joint_jitter_scale': 0.05,
            'hand_joint_drift_scale': 0.45,
            'hard_mode_probability': 0.25,
            'hard_obj_gaussian_rot_strength': 2.55,
            'hard_obj_gaussian_trans_strength': 0.0065,
            'hard_obj_rot_drift_scale': 0.75,
            'hard_obj_trans_drift_scale': 0.45,
            'hard_drift_per_frame': 0.0007,
            'low_hand_mode_probability': 0.45,
            'lowhand_obj_gaussian_rot_strength': 1.1,
            'lowhand_obj_gaussian_trans_strength': 0.005,
            'lowhand_hand_gaussian_rot_strength': 0.09,
            'lowhand_hand_gaussian_trans_strength': 0.00025,
            'lowhand_obj_rot_drift_scale': 0.65,
            'lowhand_obj_trans_drift_scale': 0.3,
            'lowhand_hand_rot_drift_scale': 0.1,
            'lowhand_hand_rot_jitter_scale': 0.02,
            'lowhand_drift_per_frame': 0.0005,
            'lowhand_hand_joint_strength': 0.55,
            'lowhand_hand_joint_drift_scale': 0.5,
        },
        'hand_joint_angle_noise': {
            'hand_joint_strength': 0.55,
            'apply_all': True,
            'frame_ratio': 1.0,
            'persistent': True,
            'jitter_scale': 0.05,
            'drift_scale': 0.5,
        },
    },
    'parsed800_lowhandmass_v7': {
        'high_gaussian': {
            'obj_rot_strength': 2.35,
            'obj_trans_strength': 0.038,
            'hand_rot_strength': 0.95,
            'hand_trans_strength': 0.0005,
            'obj_rot_persistent': True,
            'obj_rot_jitter_scale': 0.05,
            'obj_rot_drift_scale': 0.8,
            'obj_trans_persistent': True,
            'obj_trans_jitter_scale': 0.05,
            'obj_trans_drift_scale': 0.8,
            'hand_rot_persistent': True,
            'hand_rot_jitter_scale': 0.05,
            'hand_rot_drift_scale': 0.8,
            'hand_trans_persistent': True,
            'hand_trans_jitter_scale': 0.05,
            'hand_trans_drift_scale': 0.2,
        },
        'hand_away_bias': {
            'obj_gaussian_rot_strength': 2.1,
            'obj_gaussian_trans_strength': 0.015,
            'hand_gaussian_rot_strength': 0.8,
            'hand_gaussian_trans_strength': 0.00025,
            'obj_rot_persistent': True,
            'obj_rot_jitter_scale': 0.05,
            'obj_rot_drift_scale': 0.6,
            'obj_trans_persistent': True,
            'obj_trans_jitter_scale': 0.05,
            'obj_trans_drift_scale': 0.4,
            'hand_rot_persistent': True,
            'hand_rot_jitter_scale': 0.05,
            'hand_rot_drift_scale': 0.6,
            'hand_trans_persistent': True,
            'hand_trans_jitter_scale': 0.05,
            'hand_trans_drift_scale': 0.2,
            'bias_magnitude': 0.042,
            'bias_target': 'object',
            'apply_all': True,
            'frame_ratio': 1.0,
            'hand_joint_strength': 0.55,
            'hand_joint_apply_all': True,
            'hand_joint_frame_ratio': 1.0,
            'hand_joint_persistent': True,
            'hand_joint_jitter_scale': 0.05,
            'hand_joint_drift_scale': 0.5,
        },
        'obj_cumulative_drift': {
            'obj_gaussian_rot_strength': 0.8,
            'obj_gaussian_trans_strength': 0.006,
            'hand_gaussian_rot_strength': 0.8,
            'hand_gaussian_trans_strength': 0.00025,
            'obj_rot_persistent': True,
            'obj_rot_jitter_scale': 0.05,
            'obj_rot_drift_scale': 0.6,
            'obj_trans_persistent': True,
            'obj_trans_jitter_scale': 0.05,
            'obj_trans_drift_scale': 0.4,
            'hand_rot_persistent': True,
            'hand_rot_jitter_scale': 0.05,
            'hand_rot_drift_scale': 0.6,
            'hand_trans_persistent': True,
            'hand_trans_jitter_scale': 0.05,
            'hand_trans_drift_scale': 0.2,
            'drift_per_frame': 0.0006,
            'start_frame': 0,
            'hand_joint_strength': 0.5,
            'hand_joint_apply_all': True,
            'hand_joint_frame_ratio': 1.0,
            'hand_joint_persistent': True,
            'hand_joint_jitter_scale': 0.05,
            'hand_joint_drift_scale': 0.45,
            'hard_mode_probability': 0.25,
            'hard_obj_gaussian_rot_strength': 2.55,
            'hard_obj_gaussian_trans_strength': 0.0065,
            'hard_obj_rot_drift_scale': 0.75,
            'hard_obj_trans_drift_scale': 0.45,
            'hard_drift_per_frame': 0.0007,
            'low_hand_mode_probability': 0.65,
            'lowhand_obj_gaussian_rot_strength': 1.1,
            'lowhand_obj_gaussian_trans_strength': 0.005,
            'lowhand_hand_gaussian_rot_strength': 0.09,
            'lowhand_hand_gaussian_trans_strength': 0.00025,
            'lowhand_obj_rot_drift_scale': 0.65,
            'lowhand_obj_trans_drift_scale': 0.3,
            'lowhand_hand_rot_drift_scale': 0.1,
            'lowhand_hand_rot_jitter_scale': 0.02,
            'lowhand_drift_per_frame': 0.0005,
            'lowhand_hand_joint_strength': 0.55,
            'lowhand_hand_joint_drift_scale': 0.5,
        },
        'hand_joint_angle_noise': {
            'hand_joint_strength': 0.55,
            'apply_all': True,
            'frame_ratio': 1.0,
            'persistent': True,
            'jitter_scale': 0.05,
            'drift_scale': 0.5,
        },
    },
    'parsed800_lowhandpose_v8': {
        'high_gaussian': {
            'obj_rot_strength': 2.35,
            'obj_trans_strength': 0.038,
            'hand_rot_strength': 0.95,
            'hand_trans_strength': 0.0005,
            'obj_rot_persistent': True,
            'obj_rot_jitter_scale': 0.05,
            'obj_rot_drift_scale': 0.8,
            'obj_trans_persistent': True,
            'obj_trans_jitter_scale': 0.05,
            'obj_trans_drift_scale': 0.8,
            'hand_rot_persistent': True,
            'hand_rot_jitter_scale': 0.05,
            'hand_rot_drift_scale': 0.8,
            'hand_trans_persistent': True,
            'hand_trans_jitter_scale': 0.05,
            'hand_trans_drift_scale': 0.2,
        },
        'hand_away_bias': {
            'obj_gaussian_rot_strength': 2.1,
            'obj_gaussian_trans_strength': 0.015,
            'hand_gaussian_rot_strength': 0.8,
            'hand_gaussian_trans_strength': 0.00025,
            'obj_rot_persistent': True,
            'obj_rot_jitter_scale': 0.05,
            'obj_rot_drift_scale': 0.6,
            'obj_trans_persistent': True,
            'obj_trans_jitter_scale': 0.05,
            'obj_trans_drift_scale': 0.4,
            'hand_rot_persistent': True,
            'hand_rot_jitter_scale': 0.05,
            'hand_rot_drift_scale': 0.6,
            'hand_trans_persistent': True,
            'hand_trans_jitter_scale': 0.05,
            'hand_trans_drift_scale': 0.2,
            'bias_magnitude': 0.042,
            'bias_target': 'object',
            'apply_all': True,
            'frame_ratio': 1.0,
            'hand_joint_strength': 0.55,
            'hand_joint_apply_all': True,
            'hand_joint_frame_ratio': 1.0,
            'hand_joint_persistent': True,
            'hand_joint_jitter_scale': 0.05,
            'hand_joint_drift_scale': 0.5,
        },
        'obj_cumulative_drift': {
            'obj_gaussian_rot_strength': 0.8,
            'obj_gaussian_trans_strength': 0.006,
            'hand_gaussian_rot_strength': 0.8,
            'hand_gaussian_trans_strength': 0.00025,
            'obj_rot_persistent': True,
            'obj_rot_jitter_scale': 0.05,
            'obj_rot_drift_scale': 0.6,
            'obj_trans_persistent': True,
            'obj_trans_jitter_scale': 0.05,
            'obj_trans_drift_scale': 0.4,
            'hand_rot_persistent': True,
            'hand_rot_jitter_scale': 0.05,
            'hand_rot_drift_scale': 0.6,
            'hand_trans_persistent': True,
            'hand_trans_jitter_scale': 0.05,
            'hand_trans_drift_scale': 0.2,
            'drift_per_frame': 0.0006,
            'start_frame': 0,
            'hand_joint_strength': 0.5,
            'hand_joint_apply_all': True,
            'hand_joint_frame_ratio': 1.0,
            'hand_joint_persistent': True,
            'hand_joint_jitter_scale': 0.05,
            'hand_joint_drift_scale': 0.45,
            'hard_mode_probability': 0.25,
            'hard_obj_gaussian_rot_strength': 2.55,
            'hard_obj_gaussian_trans_strength': 0.0065,
            'hard_obj_rot_drift_scale': 0.75,
            'hard_obj_trans_drift_scale': 0.45,
            'hard_drift_per_frame': 0.0007,
            'low_hand_mode_probability': 0.65,
            'lowhand_obj_gaussian_rot_strength': 1.1,
            'lowhand_obj_gaussian_trans_strength': 0.005,
            'lowhand_hand_gaussian_rot_strength': 0.09,
            'lowhand_hand_gaussian_trans_strength': 0.00025,
            'lowhand_obj_rot_drift_scale': 0.65,
            'lowhand_obj_trans_drift_scale': 0.3,
            'lowhand_hand_rot_drift_scale': 0.1,
            'lowhand_hand_rot_jitter_scale': 0.02,
            'lowhand_drift_per_frame': 0.0005,
            'lowhand_hand_joint_strength': 0.55,
            'lowhand_hand_joint_drift_scale': 0.5,
            'lowhand_hand_joint_bias_scale': 1.0,
            'lowhand_hand_joint_bias_vector': [
                -0.102518, -0.244412, 0.042787, -0.044536, -0.124184,
                0.70931, -0.698714, 0.033124, -0.412379, -0.243895,
                0.399759, 0.726089, -0.517125, -0.536867, 1.362633,
                -0.03293, 0.243462, 1.275304, -0.632925, -0.134777,
                0.584249, -0.426402, 0.513807, 0.545928, -0.697629,
                0.193434, 0.124353, -0.223146, 0.110321, 0.542639,
                -0.607514, -0.058624, 0.731441, 0.121769, 0.113625,
                0.469715, 1.090049, 0.139097, 0.213539, -0.46063,
                -0.135637, 0.133605, 0.582131, 0.034811, 0.165583,
            ],
        },
        'hand_joint_angle_noise': {
            'hand_joint_strength': 0.55,
            'apply_all': True,
            'frame_ratio': 1.0,
            'persistent': True,
            'jitter_scale': 0.05,
            'drift_scale': 0.5,
        },
    },
    'parsed800_lowhandbalance_v9': {
        'high_gaussian': {
            'obj_rot_strength': 2.35,
            'obj_trans_strength': 0.038,
            'hand_rot_strength': 0.95,
            'hand_trans_strength': 0.0005,
            'obj_rot_persistent': True,
            'obj_rot_jitter_scale': 0.05,
            'obj_rot_drift_scale': 0.8,
            'obj_trans_persistent': True,
            'obj_trans_jitter_scale': 0.05,
            'obj_trans_drift_scale': 0.8,
            'hand_rot_persistent': True,
            'hand_rot_jitter_scale': 0.05,
            'hand_rot_drift_scale': 0.8,
            'hand_trans_persistent': True,
            'hand_trans_jitter_scale': 0.05,
            'hand_trans_drift_scale': 0.2,
        },
        'hand_away_bias': {
            'obj_gaussian_rot_strength': 2.1,
            'obj_gaussian_trans_strength': 0.015,
            'hand_gaussian_rot_strength': 0.8,
            'hand_gaussian_trans_strength': 0.00025,
            'obj_rot_persistent': True,
            'obj_rot_jitter_scale': 0.05,
            'obj_rot_drift_scale': 0.6,
            'obj_trans_persistent': True,
            'obj_trans_jitter_scale': 0.05,
            'obj_trans_drift_scale': 0.4,
            'hand_rot_persistent': True,
            'hand_rot_jitter_scale': 0.05,
            'hand_rot_drift_scale': 0.6,
            'hand_trans_persistent': True,
            'hand_trans_jitter_scale': 0.05,
            'hand_trans_drift_scale': 0.2,
            'bias_magnitude': 0.042,
            'bias_target': 'object',
            'apply_all': True,
            'frame_ratio': 1.0,
            'hand_joint_strength': 0.55,
            'hand_joint_apply_all': True,
            'hand_joint_frame_ratio': 1.0,
            'hand_joint_persistent': True,
            'hand_joint_jitter_scale': 0.05,
            'hand_joint_drift_scale': 0.5,
        },
        'obj_cumulative_drift': {
            'obj_gaussian_rot_strength': 0.8,
            'obj_gaussian_trans_strength': 0.006,
            'hand_gaussian_rot_strength': 0.8,
            'hand_gaussian_trans_strength': 0.00025,
            'obj_rot_persistent': True,
            'obj_rot_jitter_scale': 0.05,
            'obj_rot_drift_scale': 0.6,
            'obj_trans_persistent': True,
            'obj_trans_jitter_scale': 0.05,
            'obj_trans_drift_scale': 0.4,
            'hand_rot_persistent': True,
            'hand_rot_jitter_scale': 0.05,
            'hand_rot_drift_scale': 0.6,
            'hand_trans_persistent': True,
            'hand_trans_jitter_scale': 0.05,
            'hand_trans_drift_scale': 0.2,
            'drift_per_frame': 0.0006,
            'start_frame': 0,
            'hand_joint_strength': 0.5,
            'hand_joint_apply_all': True,
            'hand_joint_frame_ratio': 1.0,
            'hand_joint_persistent': True,
            'hand_joint_jitter_scale': 0.05,
            'hand_joint_drift_scale': 0.45,
            'hard_mode_probability': 0.25,
            'hard_obj_gaussian_rot_strength': 2.55,
            'hard_obj_gaussian_trans_strength': 0.0065,
            'hard_obj_rot_drift_scale': 0.75,
            'hard_obj_trans_drift_scale': 0.45,
            'hard_drift_per_frame': 0.0007,
            'low_hand_mode_probability': 0.65,
            'lowhand_obj_gaussian_rot_strength': 1.1,
            'lowhand_obj_gaussian_trans_strength': 0.005,
            'lowhand_hand_gaussian_rot_strength': 0.09,
            'lowhand_hand_gaussian_trans_strength': 0.00025,
            'lowhand_obj_rot_drift_scale': 0.65,
            'lowhand_obj_trans_drift_scale': 0.3,
            'lowhand_hand_rot_drift_scale': 0.1,
            'lowhand_hand_rot_jitter_scale': 0.02,
            'lowhand_drift_per_frame': 0.0005,
            'lowhand_hand_joint_strength': 0.55,
            'lowhand_hand_joint_drift_scale': 0.5,
            'lowhand_hand_joint_bias_scale': 0.4,
            'lowhand_hand_joint_bias_vector': [
                -0.102518, -0.244412, 0.042787, -0.044536, -0.124184,
                0.70931, -0.698714, 0.033124, -0.412379, -0.243895,
                0.399759, 0.726089, -0.517125, -0.536867, 1.362633,
                -0.03293, 0.243462, 1.275304, -0.632925, -0.134777,
                0.584249, -0.426402, 0.513807, 0.545928, -0.697629,
                0.193434, 0.124353, -0.223146, 0.110321, 0.542639,
                -0.607514, -0.058624, 0.731441, 0.121769, 0.113625,
                0.469715, 1.090049, 0.139097, 0.213539, -0.46063,
                -0.135637, 0.133605, 0.582131, 0.034811, 0.165583,
            ],
        },
        'hand_joint_angle_noise': {
            'hand_joint_strength': 0.55,
            'apply_all': True,
            'frame_ratio': 1.0,
            'persistent': True,
            'jitter_scale': 0.05,
            'drift_scale': 0.5,
        },
    },
    'parsed800_lowhandproto_v10': {
        'high_gaussian': {
            'obj_rot_strength': 0.9,
            'obj_trans_strength': 0.02,
            'hand_rot_strength': 0.95,
            'hand_trans_strength': 0.0005,
            'obj_rot_persistent': True,
            'obj_rot_jitter_scale': 0.05,
            'obj_rot_drift_scale': 0.8,
            'obj_trans_persistent': True,
            'obj_trans_jitter_scale': 0.05,
            'obj_trans_drift_scale': 0.8,
            'hand_rot_persistent': True,
            'hand_rot_jitter_scale': 0.05,
            'hand_rot_drift_scale': 0.8,
            'hand_trans_persistent': True,
            'hand_trans_jitter_scale': 0.05,
            'hand_trans_drift_scale': 0.2,
        },
        'hand_away_bias': {
            'obj_gaussian_rot_strength': 0.8,
            'obj_gaussian_trans_strength': 0.008,
            'hand_gaussian_rot_strength': 0.8,
            'hand_gaussian_trans_strength': 0.00025,
            'obj_rot_persistent': True,
            'obj_rot_jitter_scale': 0.05,
            'obj_rot_drift_scale': 0.6,
            'obj_trans_persistent': True,
            'obj_trans_jitter_scale': 0.05,
            'obj_trans_drift_scale': 0.4,
            'hand_rot_persistent': True,
            'hand_rot_jitter_scale': 0.05,
            'hand_rot_drift_scale': 0.6,
            'hand_trans_persistent': True,
            'hand_trans_jitter_scale': 0.05,
            'hand_trans_drift_scale': 0.2,
            'bias_magnitude': 0.022,
            'bias_target': 'object',
            'apply_all': True,
            'frame_ratio': 1.0,
            'hand_joint_strength': 0.55,
            'hand_joint_apply_all': True,
            'hand_joint_frame_ratio': 1.0,
            'hand_joint_persistent': True,
            'hand_joint_jitter_scale': 0.05,
            'hand_joint_drift_scale': 0.5,
        },
        'obj_cumulative_drift': {
            'obj_gaussian_rot_strength': 0.8,
            'obj_gaussian_trans_strength': 0.006,
            'hand_gaussian_rot_strength': 0.8,
            'hand_gaussian_trans_strength': 0.00025,
            'obj_rot_persistent': True,
            'obj_rot_jitter_scale': 0.05,
            'obj_rot_drift_scale': 0.6,
            'obj_trans_persistent': True,
            'obj_trans_jitter_scale': 0.05,
            'obj_trans_drift_scale': 0.4,
            'hand_rot_persistent': True,
            'hand_rot_jitter_scale': 0.05,
            'hand_rot_drift_scale': 0.6,
            'hand_trans_persistent': True,
            'hand_trans_jitter_scale': 0.05,
            'hand_trans_drift_scale': 0.2,
            'drift_per_frame': 0.0006,
            'start_frame': 0,
            'hand_joint_strength': 0.5,
            'hand_joint_apply_all': True,
            'hand_joint_frame_ratio': 1.0,
            'hand_joint_persistent': True,
            'hand_joint_jitter_scale': 0.05,
            'hand_joint_drift_scale': 0.45,
            'hard_mode_probability': 0.25,
            'hard_obj_gaussian_rot_strength': 2.55,
            'hard_obj_gaussian_trans_strength': 0.0065,
            'hard_obj_rot_drift_scale': 0.75,
            'hard_obj_trans_drift_scale': 0.45,
            'hard_drift_per_frame': 0.0007,
            'low_hand_mode_probability': 0.65,
            'lowhand_obj_gaussian_rot_strength': 1.1,
            'lowhand_obj_gaussian_trans_strength': 0.005,
            'lowhand_hand_gaussian_rot_strength': 0.09,
            'lowhand_hand_gaussian_trans_strength': 0.00025,
            'lowhand_obj_rot_drift_scale': 0.65,
            'lowhand_obj_trans_drift_scale': 0.3,
            'lowhand_hand_rot_drift_scale': 0.1,
            'lowhand_hand_rot_jitter_scale': 0.02,
            'lowhand_drift_per_frame': 0.0005,
            'lowhand_hand_joint_strength': 0.55,
            'lowhand_hand_joint_drift_scale': 0.5,
            'lowhand_hand_joint_prototype_bank_json': str(DEFAULT_LOWHAND_PROTOTYPE_BANK),
            'lowhand_hand_joint_match_mean': True,
        },
        'hand_joint_angle_noise': {
            'hand_joint_strength': 0.55,
            'apply_all': True,
            'frame_ratio': 1.0,
            'persistent': True,
            'jitter_scale': 0.05,
            'drift_scale': 0.5,
        },
    },
    'parsed800_lowhandproto_v11': {
        'high_gaussian': {
            'obj_rot_strength': 0.9,
            'obj_trans_strength': 0.02,
            'hand_rot_strength': 0.95,
            'hand_trans_strength': 0.0005,
            'obj_rot_persistent': True,
            'obj_rot_jitter_scale': 0.05,
            'obj_rot_drift_scale': 0.8,
            'obj_trans_persistent': True,
            'obj_trans_jitter_scale': 0.05,
            'obj_trans_drift_scale': 0.8,
            'hand_rot_persistent': True,
            'hand_rot_jitter_scale': 0.05,
            'hand_rot_drift_scale': 0.8,
            'hand_trans_persistent': True,
            'hand_trans_jitter_scale': 0.05,
            'hand_trans_drift_scale': 0.2,
        },
        'hand_away_bias': {
            'obj_gaussian_rot_strength': 0.8,
            'obj_gaussian_trans_strength': 0.008,
            'hand_gaussian_rot_strength': 0.8,
            'hand_gaussian_trans_strength': 0.00025,
            'obj_rot_persistent': True,
            'obj_rot_jitter_scale': 0.05,
            'obj_rot_drift_scale': 0.6,
            'obj_trans_persistent': True,
            'obj_trans_jitter_scale': 0.05,
            'obj_trans_drift_scale': 0.4,
            'hand_rot_persistent': True,
            'hand_rot_jitter_scale': 0.05,
            'hand_rot_drift_scale': 0.6,
            'hand_trans_persistent': True,
            'hand_trans_jitter_scale': 0.05,
            'hand_trans_drift_scale': 0.2,
            'bias_magnitude': 0.022,
            'bias_target': 'object',
            'apply_all': True,
            'frame_ratio': 1.0,
            'hand_joint_strength': 0.55,
            'hand_joint_apply_all': True,
            'hand_joint_frame_ratio': 1.0,
            'hand_joint_persistent': True,
            'hand_joint_jitter_scale': 0.05,
            'hand_joint_drift_scale': 0.5,
        },
        'obj_cumulative_drift': {
            'obj_gaussian_rot_strength': 0.8,
            'obj_gaussian_trans_strength': 0.006,
            'hand_gaussian_rot_strength': 0.8,
            'hand_gaussian_trans_strength': 0.00025,
            'obj_rot_persistent': True,
            'obj_rot_jitter_scale': 0.05,
            'obj_rot_drift_scale': 0.6,
            'obj_trans_persistent': True,
            'obj_trans_jitter_scale': 0.05,
            'obj_trans_drift_scale': 0.4,
            'hand_rot_persistent': True,
            'hand_rot_jitter_scale': 0.05,
            'hand_rot_drift_scale': 0.6,
            'hand_trans_persistent': True,
            'hand_trans_jitter_scale': 0.05,
            'hand_trans_drift_scale': 0.2,
            'drift_per_frame': 0.0006,
            'start_frame': 0,
            'hand_joint_strength': 0.5,
            'hand_joint_apply_all': True,
            'hand_joint_frame_ratio': 1.0,
            'hand_joint_persistent': True,
            'hand_joint_jitter_scale': 0.05,
            'hand_joint_drift_scale': 0.45,
            'hard_mode_probability': 0.25,
            'hard_obj_gaussian_rot_strength': 2.55,
            'hard_obj_gaussian_trans_strength': 0.0065,
            'hard_obj_rot_drift_scale': 0.75,
            'hard_obj_trans_drift_scale': 0.45,
            'hard_drift_per_frame': 0.0007,
            'low_hand_mode_probability': 0.65,
            'lowhand_obj_gaussian_rot_strength': 1.1,
            'lowhand_obj_gaussian_trans_strength': 0.005,
            'lowhand_hand_gaussian_rot_strength': 0.09,
            'lowhand_hand_gaussian_trans_strength': 0.00025,
            'lowhand_obj_rot_drift_scale': 0.65,
            'lowhand_obj_trans_drift_scale': 0.3,
            'lowhand_hand_rot_drift_scale': 0.1,
            'lowhand_hand_rot_jitter_scale': 0.02,
            'lowhand_drift_per_frame': 0.0005,
            'lowhand_hand_joint_strength': 0.55,
            'lowhand_hand_joint_drift_scale': 0.5,
            'lowhand_hand_joint_prototype_bank_json': str(DEFAULT_LOWHAND_PROTOTYPE_BANK),
            'lowhand_hand_joint_match_mean': True,
            'lowhand_prototype_scalar_conditioning': True,
            'lowhand_prototype_min_scale': 0.5,
            'lowhand_prototype_max_scale': 1.5,
        },
        'hand_joint_angle_noise': {
            'hand_joint_strength': 0.55,
            'apply_all': True,
            'frame_ratio': 1.0,
            'persistent': True,
            'jitter_scale': 0.05,
            'drift_scale': 0.5,
        },
    },
    'parsed800_lowhandproto_v12': {
        'high_gaussian': {
            'obj_rot_strength': 0.9,
            'obj_trans_strength': 0.02,
            'hand_rot_strength': 0.95,
            'hand_trans_strength': 0.0005,
            'obj_rot_persistent': True,
            'obj_rot_jitter_scale': 0.05,
            'obj_rot_drift_scale': 0.8,
            'obj_trans_persistent': True,
            'obj_trans_jitter_scale': 0.05,
            'obj_trans_drift_scale': 0.8,
            'hand_rot_persistent': True,
            'hand_rot_jitter_scale': 0.05,
            'hand_rot_drift_scale': 0.8,
            'hand_trans_persistent': True,
            'hand_trans_jitter_scale': 0.05,
            'hand_trans_drift_scale': 0.2,
        },
        'hand_away_bias': {
            'obj_gaussian_rot_strength': 0.8,
            'obj_gaussian_trans_strength': 0.008,
            'hand_gaussian_rot_strength': 0.8,
            'hand_gaussian_trans_strength': 0.00025,
            'obj_rot_persistent': True,
            'obj_rot_jitter_scale': 0.05,
            'obj_rot_drift_scale': 0.6,
            'obj_trans_persistent': True,
            'obj_trans_jitter_scale': 0.05,
            'obj_trans_drift_scale': 0.4,
            'hand_rot_persistent': True,
            'hand_rot_jitter_scale': 0.05,
            'hand_rot_drift_scale': 0.6,
            'hand_trans_persistent': True,
            'hand_trans_jitter_scale': 0.05,
            'hand_trans_drift_scale': 0.2,
            'bias_magnitude': 0.022,
            'bias_target': 'object',
            'apply_all': True,
            'frame_ratio': 1.0,
            'hand_joint_strength': 0.55,
            'hand_joint_apply_all': True,
            'hand_joint_frame_ratio': 1.0,
            'hand_joint_persistent': True,
            'hand_joint_jitter_scale': 0.05,
            'hand_joint_drift_scale': 0.5,
        },
        'obj_cumulative_drift': {
            'obj_gaussian_rot_strength': 0.8,
            'obj_gaussian_trans_strength': 0.006,
            'hand_gaussian_rot_strength': 0.8,
            'hand_gaussian_trans_strength': 0.00025,
            'obj_rot_persistent': True,
            'obj_rot_jitter_scale': 0.05,
            'obj_rot_drift_scale': 0.6,
            'obj_trans_persistent': True,
            'obj_trans_jitter_scale': 0.05,
            'obj_trans_drift_scale': 0.4,
            'hand_rot_persistent': True,
            'hand_rot_jitter_scale': 0.05,
            'hand_rot_drift_scale': 0.6,
            'hand_trans_persistent': True,
            'hand_trans_jitter_scale': 0.05,
            'hand_trans_drift_scale': 0.2,
            'drift_per_frame': 0.0006,
            'start_frame': 0,
            'hand_joint_strength': 0.5,
            'hand_joint_apply_all': True,
            'hand_joint_frame_ratio': 1.0,
            'hand_joint_persistent': True,
            'hand_joint_jitter_scale': 0.05,
            'hand_joint_drift_scale': 0.45,
            'hard_mode_probability': 0.25,
            'hard_obj_gaussian_rot_strength': 2.55,
            'hard_obj_gaussian_trans_strength': 0.0065,
            'hard_obj_rot_drift_scale': 0.75,
            'hard_obj_trans_drift_scale': 0.45,
            'hard_drift_per_frame': 0.0007,
            'low_hand_mode_probability': 0.65,
            'lowhand_obj_gaussian_rot_strength': 1.1,
            'lowhand_obj_gaussian_trans_strength': 0.005,
            'lowhand_hand_gaussian_rot_strength': 0.09,
            'lowhand_hand_gaussian_trans_strength': 0.00025,
            'lowhand_obj_rot_drift_scale': 0.65,
            'lowhand_obj_trans_drift_scale': 0.3,
            'lowhand_hand_rot_drift_scale': 0.1,
            'lowhand_hand_rot_jitter_scale': 0.02,
            'lowhand_drift_per_frame': 0.0005,
            'lowhand_hand_joint_strength': 0.55,
            'lowhand_hand_joint_drift_scale': 0.5,
            'lowhand_hand_joint_prototype_bank_json': str(DEFAULT_LOWHAND_PROTOTYPE_BANK),
            'lowhand_hand_joint_match_mean': True,
            'lowhand_prototype_scalar_conditioning': True,
            'lowhand_prototype_min_scale': 0.5,
            'lowhand_prototype_max_scale': 1.5,
            'lowhand_prototype_hard_quantile_gate': 0.6,
            'lowhand_prototype_hard_mix': 1.0,
        },
        'hand_joint_angle_noise': {
            'hand_joint_strength': 0.55,
            'apply_all': True,
            'frame_ratio': 1.0,
            'persistent': True,
            'jitter_scale': 0.05,
            'drift_scale': 0.5,
        },
    },
}

PERTURBATION_PRESETS['parsed800_lowhandproto_v13'] = json.loads(
    json.dumps(PERTURBATION_PRESETS['parsed800_lowhandproto_v12'])
)
PERTURBATION_PRESETS['parsed800_lowhandproto_v13']['obj_cumulative_drift'].update(
    {
        'lowhand_prototype_select_hard_quantile': 0.6,
        'lowhand_prototype_select_hard_probability': 0.85,
    }
)


def get_np():
    import numpy as np
    return np


def get_rotation():
    from scipy.spatial.transform import Rotation as Rotation
    return Rotation


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description='Build DexYCB GT-side perturbed trajectory files for PIOM pretraining')
    ap.add_argument('--gt_root', default=str(DEFAULT_GT_ROOT))
    ap.add_argument('--split_index', default=str(DEFAULT_SPLIT_INDEX))
    ap.add_argument('--output_root', default=str(DEFAULT_OUTPUT_ROOT))
    ap.add_argument('--split_name', default='all', help='official split name such as s0_train; use all to keep every available item')
    ap.add_argument('--limit_sequences', type=int, default=0, help='0 means no limit')
    ap.add_argument('--num_shards', type=int, default=1, help='split selected items into N deterministic shards')
    ap.add_argument('--shard_index', type=int, default=0, help='0-based shard index to process')
    ap.add_argument('--skip_index_write', action='store_true', help='skip writing aggregate index/json manifests for shard workers')
    ap.add_argument('--seed', type=int, default=20260321)
    ap.add_argument('--preset', default='pinned_v1', choices=sorted(PERTURBATION_PRESETS.keys()))
    ap.add_argument('--skip_existing', action='store_true')
    ap.add_argument('--merge_only', action='store_true', help='skip generation and rebuild aggregate index/json files from existing outputs')
    return ap.parse_args()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding='utf-8'))


_LOWHAND_PROTOTYPE_BANKS: dict[str, dict[str, list[dict[str, object]]]] = {}


def load_lowhand_prototype_bank(path: str | Path) -> dict[str, list[dict[str, object]]]:
    resolved = str(Path(path).resolve())
    if resolved not in _LOWHAND_PROTOTYPE_BANKS:
        payload = load_json(Path(resolved))
        rows = payload['items'] if isinstance(payload, dict) and 'items' in payload else payload
        by_object: dict[str, list[dict[str, object]]] = {}
        for row in rows:
            object_name = str(row['object_name'])
            by_object.setdefault(object_name, []).append(row)
        _LOWHAND_PROTOTYPE_BANKS[resolved] = by_object
    return _LOWHAND_PROTOTYPE_BANKS[resolved]


def sample_lowhand_prototype(state: dict[str, object], params: dict[str, object], rng):
    bank_path = params.get('hand_joint_prototype_bank_json', '')
    if not bank_path:
        return None
    by_object = load_lowhand_prototype_bank(str(bank_path))
    object_name = str(state.get('object_name', ''))
    rows = by_object.get(object_name) or []
    if not rows:
        all_rows: list[dict[str, object]] = []
        for values in by_object.values():
            all_rows.extend(values)
        rows = all_rows
    if not rows:
        return None
    hard_gate = float(params.get('prototype_select_hard_quantile', 1.1))
    hard_probability = float(params.get('prototype_select_hard_probability', 0.0))
    if hard_probability > 0.0 and hard_gate < 1.0:
        np = get_np()
        scored_rows: list[tuple[dict[str, object], float]] = []
        for row in rows:
            score = max(
                prototype_metric_quantile(rows, row, 'object_rot_deg'),
                prototype_metric_quantile(rows, row, 'relative_trans_mm'),
            )
            if score >= hard_gate:
                scored_rows.append((row, score))
        if scored_rows and float(rng.random()) < hard_probability:
            weights = np.asarray(
                [max(score - hard_gate, 1e-3) for _, score in scored_rows],
                dtype=np.float32,
            )
            weights = weights / weights.sum()
            idx = int(rng.choice(len(scored_rows), p=weights))
            return scored_rows[idx][0]
    idx = int(rng.integers(0, len(rows)))
    return rows[idx]


def prototype_metric_mean(rows: list[dict[str, object]], key: str) -> float:
    np = get_np()
    if not rows:
        return 0.0
    return float(np.mean([float(row[key]) for row in rows]))


def blend_scalar(base_value: float, hard_value: float, alpha: float) -> float:
    return float(base_value * (1.0 - alpha) + hard_value * alpha)


def prototype_metric_quantile(rows: list[dict[str, object]], prototype: dict[str, object], key: str) -> float:
    np = get_np()
    if not rows:
        return 0.0
    values = np.asarray(sorted(float(row[key]) for row in rows), dtype=np.float32)
    value = float(prototype[key])
    rank = int(np.searchsorted(values, value, side='right'))
    return float(rank / len(values))


def apply_lowhand_prototype_scalar_conditioning(
    state: dict[str, object],
    params: dict[str, object],
    active_params: dict[str, object],
    prototype: dict[str, object],
) -> None:
    bank_path = active_params.get('hand_joint_prototype_bank_json', '')
    if not bank_path:
        return
    by_object = load_lowhand_prototype_bank(str(bank_path))
    object_name = str(state.get('object_name', ''))
    rows = by_object.get(object_name) or []
    if not rows:
        return

    min_scale = float(active_params.get('prototype_min_scale', 0.5))
    max_scale = float(active_params.get('prototype_max_scale', 1.5))

    def scale_for(metric: str) -> float:
        mean_value = prototype_metric_mean(rows, metric)
        if mean_value <= 1e-8:
            return 1.0
        raw = float(prototype[metric]) / mean_value
        np = get_np()
        return float(np.clip(raw, min_scale, max_scale))

    rot_scale = scale_for('object_rot_deg')
    trans_scale = scale_for('relative_trans_mm')
    joint_scale = scale_for('hand_joint_l2')

    active_params['obj_gaussian_rot_strength'] = float(active_params['obj_gaussian_rot_strength']) * rot_scale
    active_params['obj_rot_drift_scale'] = float(active_params['obj_rot_drift_scale']) * rot_scale
    active_params['obj_gaussian_trans_strength'] = float(active_params['obj_gaussian_trans_strength']) * trans_scale
    active_params['obj_trans_drift_scale'] = float(active_params['obj_trans_drift_scale']) * trans_scale
    active_params['drift_per_frame'] = float(active_params['drift_per_frame']) * max(rot_scale, trans_scale)
    active_params['hand_joint_strength'] = float(active_params['hand_joint_strength']) * joint_scale
    active_params['hand_joint_drift_scale'] = float(active_params['hand_joint_drift_scale']) * joint_scale

    hard_gate = float(active_params.get('prototype_hard_quantile_gate', 1.1))
    hard_mix = float(active_params.get('prototype_hard_mix', 0.0))
    if hard_mix <= 0.0 or hard_gate >= 1.0:
        return
    rot_q = prototype_metric_quantile(rows, prototype, 'object_rot_deg')
    trans_q = prototype_metric_quantile(rows, prototype, 'relative_trans_mm')
    hard_alpha = max(rot_q, trans_q)
    if hard_alpha <= hard_gate:
        return
    normalized = min(max((hard_alpha - hard_gate) / max(1.0 - hard_gate, 1e-6), 0.0), 1.0)
    mix_alpha = normalized * hard_mix
    active_params['obj_gaussian_rot_strength'] = blend_scalar(
        float(active_params['obj_gaussian_rot_strength']),
        float(params.get('hard_obj_gaussian_rot_strength', active_params['obj_gaussian_rot_strength'])),
        mix_alpha,
    )
    active_params['obj_rot_drift_scale'] = blend_scalar(
        float(active_params['obj_rot_drift_scale']),
        float(params.get('hard_obj_rot_drift_scale', active_params['obj_rot_drift_scale'])),
        mix_alpha,
    )
    active_params['obj_gaussian_trans_strength'] = blend_scalar(
        float(active_params['obj_gaussian_trans_strength']),
        float(params.get('hard_obj_gaussian_trans_strength', active_params['obj_gaussian_trans_strength'])),
        mix_alpha,
    )
    active_params['obj_trans_drift_scale'] = blend_scalar(
        float(active_params['obj_trans_drift_scale']),
        float(params.get('hard_obj_trans_drift_scale', active_params['obj_trans_drift_scale'])),
        mix_alpha,
    )
    active_params['drift_per_frame'] = blend_scalar(
        float(active_params['drift_per_frame']),
        float(params.get('hard_drift_per_frame', active_params['drift_per_frame'])),
        mix_alpha,
    )


def stable_seed(base_seed: int, sequence_id: str, module_name: str) -> int:
    digest = hashlib.sha256(f'{base_seed}:{sequence_id}:{module_name}'.encode('utf-8')).hexdigest()
    return int(digest[:8], 16)


def load_gt_sequence(gt_path: Path) -> dict[str, object]:
    np = get_np()
    data = np.load(gt_path, allow_pickle=True)
    return {k: data[k] for k in data.files}


def select_split_items(split_index: dict, split_name: str, limit_sequences: int, num_shards: int, shard_index: int) -> list[dict[str, object]]:
    items = split_index['items']
    if split_name != 'all':
        items = [item for item in items if split_name in item['split_memberships']]
    if limit_sequences > 0:
        items = items[: limit_sequences]
    if num_shards > 1:
        items = [item for idx, item in enumerate(items) if idx % num_shards == shard_index]
    return items


def build_index_from_existing(
    items: list[dict[str, object]],
    output_root: Path,
    split_index_path: Path,
    gt_root: Path,
    selected_split_name: str,
    preset_name: str,
    module_defaults: dict[str, dict[str, object]],
    base_seed: int,
    num_shards: int,
    shard_index: int,
) -> dict[str, object]:
    rows: list[dict[str, object]] = []
    split_rows: dict[str, list[dict[str, object]]] = {name: [] for name in OFFICIAL_SPLIT_NAMES}
    missing_count = 0
    for item in items:
        sequence_id = str(item['sequence_id'])
        gt_path = Path(str(item['gt_sequence_file']))
        split_memberships = list(item['split_memberships'])
        for module_name in module_defaults.keys():
            out_path = output_root / f'{sequence_id}__{module_name}.npz'
            if not out_path.exists():
                missing_count += 1
                continue
            row = {
                'sequence_id': sequence_id,
                'preset_name': preset_name,
                'perturbation_name': module_name,
                'source_gt_sequence_file': str(gt_path),
                'perturbed_sequence_file': str(out_path),
                'split_memberships': split_memberships,
                'seed': stable_seed(base_seed, sequence_id, module_name),
                'status': 'existing',
            }
            rows.append(row)
            for split_name in split_memberships:
                split_rows[split_name].append({
                    'sequence_id': sequence_id,
                    'preset_name': preset_name,
                    'perturbation_name': module_name,
                    'source_gt_sequence_file': str(gt_path),
                    'perturbed_sequence_file': str(out_path),
                })
    return {
        'generated_at_utc': datetime.now(timezone.utc).isoformat(),
        'gt_root': str(gt_root),
        'split_index': str(split_index_path),
        'output_root': str(output_root),
        'base_seed': base_seed,
        'selected_split_name': selected_split_name,
        'num_shards': num_shards,
        'shard_index': shard_index,
        'selected_sequence_count': len(items),
        'preset_name': preset_name,
        'preset_params': module_defaults,
        'module_names': list(module_defaults.keys()),
        'built_count': 0,
        'skipped_count': 0,
        'rebuilt_corrupt_count': 0,
        'missing_count': missing_count,
        'total_item_count': len(rows),
        'split_counts': {k: len(v) for k, v in split_rows.items()},
        'items': rows,
    }, split_rows


def transform_to_rotvec_trans(transform, valid_mask):
    np = get_np()
    Rotation = get_rotation()
    rotvec = np.zeros((transform.shape[0], 3), dtype=np.float32)
    transl = transform[:, :3, 3].astype(np.float32).copy()
    if valid_mask.any():
        rotvec[valid_mask] = Rotation.from_matrix(transform[valid_mask, :3, :3]).as_rotvec().astype(np.float32)
    return rotvec, transl


def rotvec_trans_to_transform(rotvec, transl, fallback_transform):
    Rotation = get_rotation()
    out = fallback_transform.astype('float32').copy()
    if len(rotvec) > 0:
        out[:, :3, :3] = Rotation.from_rotvec(rotvec).as_matrix().astype('float32')
        out[:, :3, 3] = transl.astype('float32')
    return out


def random_rotvec_noise(num_frames: int, sigma: float, rng):
    np = get_np()
    if sigma <= 0:
        return np.zeros((num_frames, 3), dtype=np.float32)
    axes = rng.normal(0.0, 1.0, size=(num_frames, 3)).astype(np.float32)
    norms = np.linalg.norm(axes, axis=1, keepdims=True)
    axes = axes / np.clip(norms, 1e-8, None)
    angles = rng.normal(0.0, sigma, size=(num_frames, 1)).astype(np.float32)
    return axes * angles


def persistent_rotvec_noise(num_frames: int, sigma: float, rng, jitter_scale: float, drift_scale: float):
    np = get_np()
    if sigma <= 0 or num_frames <= 0:
        return np.zeros((num_frames, 3), dtype=np.float32)
    start = random_rotvec_noise(1, sigma, rng)[0]
    drift = random_rotvec_noise(1, sigma * drift_scale, rng)[0]
    if num_frames == 1:
        base = start[None, :]
    else:
        weights = np.linspace(0.0, 1.0, num_frames, dtype=np.float32)[:, None]
        end = start + drift
        base = start[None, :] * (1.0 - weights) + end[None, :] * weights
    jitter_sigma = sigma * jitter_scale
    if jitter_sigma > 0:
        base = base + rng.normal(0.0, jitter_sigma, size=base.shape).astype(np.float32)
    return base.astype(np.float32)


def persistent_vector_noise(num_frames: int, dim: int, sigma: float, rng, jitter_scale: float, drift_scale: float):
    np = get_np()
    if sigma <= 0 or num_frames <= 0:
        return np.zeros((num_frames, dim), dtype=np.float32)
    start = rng.normal(0.0, sigma, size=(dim,)).astype(np.float32)
    end = start + rng.normal(0.0, sigma * drift_scale, size=(dim,)).astype(np.float32)
    if num_frames == 1:
        base = start[None, :]
    else:
        weights = np.linspace(0.0, 1.0, num_frames, dtype=np.float32)[:, None]
        base = start[None, :] * (1.0 - weights) + end[None, :] * weights
    jitter_sigma = sigma * jitter_scale
    if jitter_sigma > 0:
        base = base + rng.normal(0.0, jitter_sigma, size=base.shape).astype(np.float32)
    return base.astype(np.float32)


def apply_rot_noise(rotvec, valid_mask, sigma: float, rng, persistent: bool = False, jitter_scale: float = 0.05, drift_scale: float = 0.5):
    np = get_np()
    Rotation = get_rotation()
    out = rotvec.astype(np.float32).copy()
    if sigma <= 0 or not valid_mask.any():
        return out
    if persistent:
        noise = persistent_rotvec_noise(int(valid_mask.sum()), sigma, rng, jitter_scale=jitter_scale, drift_scale=drift_scale)
    else:
        noise = random_rotvec_noise(int(valid_mask.sum()), sigma, rng)
    current = Rotation.from_rotvec(out[valid_mask])
    perturb = Rotation.from_rotvec(noise)
    out[valid_mask] = (perturb * current).as_rotvec().astype(np.float32)
    return out


def apply_trans_noise(transl, valid_mask, sigma: float, rng, persistent: bool = False, jitter_scale: float = 0.05, drift_scale: float = 0.5):
    out = transl.astype('float32').copy()
    if sigma <= 0 or not valid_mask.any():
        return out
    if persistent:
        out[valid_mask] += persistent_vector_noise(int(valid_mask.sum()), out.shape[-1], sigma, rng, jitter_scale=jitter_scale, drift_scale=drift_scale)
    else:
        out[valid_mask] += rng.normal(0.0, sigma, size=out[valid_mask].shape).astype('float32')
    return out


def sample_frame_mask(valid_mask, apply_all: bool, frame_ratio: float, rng):
    np = get_np()
    if apply_all:
        return valid_mask.copy()
    valid_idx = np.flatnonzero(valid_mask)
    if len(valid_idx) == 0:
        return valid_mask.copy()
    ratio = min(max(float(frame_ratio), 0.0), 1.0)
    count = max(min(int(np.ceil(len(valid_idx) * ratio)), len(valid_idx)), 0)
    chosen = rng.choice(valid_idx, size=count, replace=False) if count > 0 else np.array([], dtype=np.int64)
    mask = np.zeros_like(valid_mask, dtype=bool)
    mask[chosen] = True
    return mask


def base_state(gt: dict[str, object]) -> dict[str, object]:
    hand_valid = gt['hand_valid_mask'].astype(bool)
    obj_valid = gt['object_valid_mask'].astype(bool)
    hand_rot, hand_trans = transform_to_rotvec_trans(gt['cam_T_wrist'], hand_valid)
    obj_rot, obj_trans = transform_to_rotvec_trans(gt['cam_T_object'], obj_valid)
    return {
        'sequence_id': gt['sequence_id'],
        'object_name': gt['object_name'],
        'hand_valid_mask': hand_valid,
        'object_valid_mask': obj_valid,
        'input_hand_rotvec': hand_rot,
        'input_hand_trans': hand_trans,
        'input_obj_rotvec': obj_rot,
        'input_obj_trans': obj_trans,
        'gt_mano_pose': gt['mano_pose'].astype('float32').copy(),
        'input_mano_pose': gt['mano_pose'].astype('float32').copy(),
    }


def apply_joint_noise_masked(state: dict[str, object], valid_mask, params: dict[str, object], rng):
    joint_sigma = float(params.get('hand_joint_strength', 0.0))
    if joint_sigma <= 0.0:
        return
    apply_all = bool(params.get('hand_joint_apply_all', params.get('apply_all', True)))
    frame_ratio = float(params.get('hand_joint_frame_ratio', params.get('frame_ratio', 0.5)))
    apply_mask = sample_frame_mask(valid_mask, apply_all, frame_ratio, rng)
    if not apply_mask.any():
        return
    mano_pose = state['input_mano_pose'].astype('float32').copy()
    persistent = bool(params.get('hand_joint_persistent', params.get('persistent', False)))
    if persistent:
        mano_pose[apply_mask, 3:] += persistent_vector_noise(
            int(apply_mask.sum()),
            mano_pose.shape[-1] - 3,
            joint_sigma,
            rng,
            jitter_scale=float(params.get('hand_joint_jitter_scale', params.get('jitter_scale', 0.05))),
            drift_scale=float(params.get('hand_joint_drift_scale', params.get('drift_scale', 0.5))),
        )
    else:
        mano_pose[apply_mask, 3:] += rng.normal(0.0, joint_sigma, size=mano_pose[apply_mask, 3:].shape).astype('float32')
    bias_scale = float(params.get('hand_joint_bias_scale', 0.0))
    if abs(bias_scale) > 0.0 and 'hand_joint_bias_vector' in params:
        np = get_np()
        bias_vector = np.asarray(params['hand_joint_bias_vector'], dtype=np.float32).reshape(-1)
        if bias_vector.shape[0] != mano_pose.shape[-1] - 3:
            raise ValueError(
                f'hand_joint_bias_vector has shape {bias_vector.shape[0]}, expected {mano_pose.shape[-1] - 3}'
        )
        mano_pose[apply_mask, 3:] += bias_vector[None, :] * bias_scale
    if bool(params.get('hand_joint_match_mean', False)) and 'hand_joint_bias_vector' in params:
        np = get_np()
        target_vector = np.asarray(params['hand_joint_bias_vector'], dtype=np.float32).reshape(-1)
        current_delta = mano_pose[apply_mask, 3:] - state['gt_mano_pose'][apply_mask, 3:]
        current_mean = current_delta.mean(axis=0) if current_delta.size else np.zeros_like(target_vector)
        correction = target_vector - current_mean
        mano_pose[apply_mask, 3:] += correction[None, :]
    state['input_mano_pose'] = mano_pose


def apply_high_gaussian(state: dict[str, object], params: dict[str, object], rng):
    state['input_obj_rotvec'] = apply_rot_noise(
        state['input_obj_rotvec'], state['object_valid_mask'], float(params['obj_rot_strength']), rng,
        persistent=bool(params.get('obj_rot_persistent', False)),
        jitter_scale=float(params.get('obj_rot_jitter_scale', 0.05)),
        drift_scale=float(params.get('obj_rot_drift_scale', 0.5)),
    )
    state['input_obj_trans'] = apply_trans_noise(
        state['input_obj_trans'], state['object_valid_mask'], float(params['obj_trans_strength']), rng,
        persistent=bool(params.get('obj_trans_persistent', False)),
        jitter_scale=float(params.get('obj_trans_jitter_scale', 0.05)),
        drift_scale=float(params.get('obj_trans_drift_scale', 0.5)),
    )
    state['input_hand_rotvec'] = apply_rot_noise(
        state['input_hand_rotvec'], state['hand_valid_mask'], float(params['hand_rot_strength']), rng,
        persistent=bool(params.get('hand_rot_persistent', False)),
        jitter_scale=float(params.get('hand_rot_jitter_scale', 0.05)),
        drift_scale=float(params.get('hand_rot_drift_scale', 0.5)),
    )
    state['input_hand_trans'] = apply_trans_noise(
        state['input_hand_trans'], state['hand_valid_mask'], float(params['hand_trans_strength']), rng,
        persistent=bool(params.get('hand_trans_persistent', False)),
        jitter_scale=float(params.get('hand_trans_jitter_scale', 0.05)),
        drift_scale=float(params.get('hand_trans_drift_scale', 0.5)),
    )
    apply_joint_noise_masked(state, state['hand_valid_mask'] & state['object_valid_mask'], params, rng)


def apply_hand_away_bias(state: dict[str, object], params: dict[str, object], rng):
    state['input_obj_rotvec'] = apply_rot_noise(
        state['input_obj_rotvec'], state['object_valid_mask'], float(params['obj_gaussian_rot_strength']), rng,
        persistent=bool(params.get('obj_rot_persistent', False)),
        jitter_scale=float(params.get('obj_rot_jitter_scale', 0.05)),
        drift_scale=float(params.get('obj_rot_drift_scale', 0.5)),
    )
    state['input_obj_trans'] = apply_trans_noise(
        state['input_obj_trans'], state['object_valid_mask'], float(params['obj_gaussian_trans_strength']), rng,
        persistent=bool(params.get('obj_trans_persistent', False)),
        jitter_scale=float(params.get('obj_trans_jitter_scale', 0.05)),
        drift_scale=float(params.get('obj_trans_drift_scale', 0.5)),
    )
    state['input_hand_rotvec'] = apply_rot_noise(
        state['input_hand_rotvec'], state['hand_valid_mask'], float(params['hand_gaussian_rot_strength']), rng,
        persistent=bool(params.get('hand_rot_persistent', False)),
        jitter_scale=float(params.get('hand_rot_jitter_scale', 0.05)),
        drift_scale=float(params.get('hand_rot_drift_scale', 0.5)),
    )
    state['input_hand_trans'] = apply_trans_noise(
        state['input_hand_trans'], state['hand_valid_mask'], float(params['hand_gaussian_trans_strength']), rng,
        persistent=bool(params.get('hand_trans_persistent', False)),
        jitter_scale=float(params.get('hand_trans_jitter_scale', 0.05)),
        drift_scale=float(params.get('hand_trans_drift_scale', 0.5)),
    )

    valid = state['hand_valid_mask'] & state['object_valid_mask']
    apply_mask = sample_frame_mask(valid, bool(params.get('apply_all', True)), float(params.get('frame_ratio', 0.5)), rng)
    if not apply_mask.any():
        return
    np = get_np()
    vec = state['input_hand_trans'][apply_mask] - state['input_obj_trans'][apply_mask]
    norm = np.linalg.norm(vec, axis=1, keepdims=True)
    direction = vec / np.clip(norm, 1e-8, None)
    bias_magnitude = float(params['bias_magnitude'])
    bias = rng.normal(bias_magnitude, max(bias_magnitude * 0.1, 1e-6), size=(apply_mask.sum(), 1)).astype(np.float32)
    bias_target = str(params.get('bias_target', 'hand')).strip().lower()
    if bias_target == 'hand':
        state['input_hand_trans'][apply_mask] += direction.astype(np.float32) * bias
    elif bias_target == 'object':
        state['input_obj_trans'][apply_mask] -= direction.astype(np.float32) * bias
    elif bias_target == 'split':
        half_bias = direction.astype(np.float32) * (bias * 0.5)
        state['input_hand_trans'][apply_mask] += half_bias
        state['input_obj_trans'][apply_mask] -= half_bias
    else:
        raise ValueError(f'unsupported bias_target: {bias_target}')
    apply_joint_noise_masked(state, valid, params, rng)


def apply_obj_cumulative_drift(state: dict[str, object], params: dict[str, object], rng):
    active_params = dict(params)
    hard_mode_probability = float(params.get('hard_mode_probability', 0.0))
    mode_draw = float(rng.random())
    if hard_mode_probability > 0.0 and mode_draw < hard_mode_probability:
        for key, value in params.items():
            if key.startswith('hard_') and key != 'hard_mode_probability':
                active_params[key[len('hard_'):]] = value
    else:
        low_hand_mode_probability = float(params.get('low_hand_mode_probability', 0.0))
        if low_hand_mode_probability > 0.0 and mode_draw < hard_mode_probability + low_hand_mode_probability:
            for key, value in params.items():
                if key.startswith('lowhand_') and key != 'low_hand_mode_probability':
                    active_params[key[len('lowhand_'):]] = value
            prototype = sample_lowhand_prototype(state, active_params, rng)
            if prototype is not None:
                active_params['hand_joint_bias_vector'] = prototype['hand_pose_vector']
                active_params['hand_joint_bias_scale'] = 1.0
                active_params['hand_joint_match_mean'] = bool(active_params.get('hand_joint_match_mean', False))
                if bool(active_params.get('prototype_scalar_conditioning', False)):
                    apply_lowhand_prototype_scalar_conditioning(state, params, active_params, prototype)

    state['input_obj_rotvec'] = apply_rot_noise(
        state['input_obj_rotvec'], state['object_valid_mask'], float(active_params['obj_gaussian_rot_strength']), rng,
        persistent=bool(active_params.get('obj_rot_persistent', False)),
        jitter_scale=float(active_params.get('obj_rot_jitter_scale', 0.05)),
        drift_scale=float(active_params.get('obj_rot_drift_scale', 0.5)),
    )
    state['input_obj_trans'] = apply_trans_noise(
        state['input_obj_trans'], state['object_valid_mask'], float(active_params['obj_gaussian_trans_strength']), rng,
        persistent=bool(active_params.get('obj_trans_persistent', False)),
        jitter_scale=float(active_params.get('obj_trans_jitter_scale', 0.05)),
        drift_scale=float(active_params.get('obj_trans_drift_scale', 0.5)),
    )
    state['input_hand_rotvec'] = apply_rot_noise(
        state['input_hand_rotvec'], state['hand_valid_mask'], float(active_params['hand_gaussian_rot_strength']), rng,
        persistent=bool(active_params.get('hand_rot_persistent', False)),
        jitter_scale=float(active_params.get('hand_rot_jitter_scale', 0.05)),
        drift_scale=float(active_params.get('hand_rot_drift_scale', 0.5)),
    )
    state['input_hand_trans'] = apply_trans_noise(
        state['input_hand_trans'], state['hand_valid_mask'], float(active_params['hand_gaussian_trans_strength']), rng,
        persistent=bool(active_params.get('hand_trans_persistent', False)),
        jitter_scale=float(active_params.get('hand_trans_jitter_scale', 0.05)),
        drift_scale=float(active_params.get('hand_trans_drift_scale', 0.5)),
    )

    valid = state['object_valid_mask']
    if not valid.any():
        return
    np = get_np()
    direction = rng.normal(0.0, 1.0, size=(3,)).astype(np.float32)
    direction = direction / np.clip(np.linalg.norm(direction), 1e-8, None)
    start_frame = max(min(int(active_params.get('start_frame', 0)), len(valid) - 1), 0)
    drift_per_frame = float(active_params['drift_per_frame'])
    steps = np.arange(len(valid), dtype=np.float32) - float(start_frame) + 1.0
    steps = np.clip(steps, a_min=0.0, a_max=None)
    offsets = steps[:, None] * direction[None, :] * drift_per_frame
    state['input_obj_trans'][valid] += offsets[valid].astype(np.float32)
    apply_joint_noise_masked(state, state['hand_valid_mask'] & state['object_valid_mask'], active_params, rng)


def apply_hand_joint_angle_noise(state: dict[str, object], params: dict[str, object], rng):
    apply_joint_noise_masked(state, state['hand_valid_mask'], params, rng)


MODULE_FUNCS = {
    'high_gaussian': apply_high_gaussian,
    'hand_away_bias': apply_hand_away_bias,
    'obj_cumulative_drift': apply_obj_cumulative_drift,
    'hand_joint_angle_noise': apply_hand_joint_angle_noise,
}


def build_perturbed_payload(gt: dict[str, object], module_name: str, params: dict[str, object], seed: int, split_memberships: list[str]):
    np = get_np()
    rng = np.random.default_rng(seed)
    state = base_state(gt)
    MODULE_FUNCS[module_name](state, params, rng)

    input_cam_T_wrist = rotvec_trans_to_transform(state['input_hand_rotvec'], state['input_hand_trans'], gt['cam_T_wrist'])
    input_cam_T_object = rotvec_trans_to_transform(state['input_obj_rotvec'], state['input_obj_trans'], gt['cam_T_object'])
    mano_shape = np.asarray(gt['mano_shape']).astype(np.float32)
    object_mesh_path = gt['object_mesh_path'].item() if hasattr(gt['object_mesh_path'], 'item') else gt['object_mesh_path']

    hand_pcd = reconstruct_hand_pcd(
        torch.from_numpy(input_cam_T_wrist.astype(np.float32)),
        torch.from_numpy(state['input_mano_pose'].astype(np.float32)),
        torch.from_numpy(mano_shape),
    ).cpu().numpy().astype(np.float32)
    object_pcd, _ = reconstruct_object_pcd_and_normals(
        torch.from_numpy(input_cam_T_object.astype(np.float32)),
        str(object_mesh_path),
    )
    object_pcd = object_pcd.cpu().numpy().astype(np.float32)

    return {
        'sequence_id': gt['sequence_id'],
        'sequence_name': gt['sequence_name'],
        'camera_serial': gt['camera_serial'],
        'object_name': gt['object_name'],
        'object_mesh_path': gt['object_mesh_path'],
        'num_frames': gt['num_frames'],
        'frame_ids': gt['frame_ids'],
        'K': gt['K'],
        'mano_shape': gt['mano_shape'],
        'hand_valid_mask': gt['hand_valid_mask'],
        'object_valid_mask': gt['object_valid_mask'],
        'hand_pcd': hand_pcd,
        'object_pcd': object_pcd,
        'input_cam_T_wrist': input_cam_T_wrist.astype(np.float32),
        'input_mano_pose': state['input_mano_pose'].astype(np.float32),
        'input_cam_T_object': input_cam_T_object.astype(np.float32),
        'perturbation_name': np.array(module_name),
        'perturbation_params_json': np.array(json.dumps(params, ensure_ascii=False, sort_keys=True)),
        'split_memberships_json': np.array(json.dumps(split_memberships, ensure_ascii=False)),
        'seed': np.array(seed, dtype=np.int64),
    }


def main() -> None:
    np = get_np()
    args = parse_args()
    if args.num_shards < 1:
        raise ValueError('--num_shards must be >= 1')
    if not (0 <= args.shard_index < args.num_shards):
        raise ValueError('--shard_index must satisfy 0 <= shard_index < num_shards')
    gt_root = Path(args.gt_root).resolve()
    split_index_path = Path(args.split_index).resolve()
    output_root = Path(args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    module_defaults = PERTURBATION_PRESETS[args.preset]

    split_index = load_json(split_index_path)
    items = select_split_items(split_index, args.split_name, args.limit_sequences, args.num_shards, args.shard_index)
    if not items:
        raise RuntimeError('no split items selected')

    if args.merge_only:
        index, split_rows = build_index_from_existing(
            items=items,
            output_root=output_root,
            split_index_path=split_index_path,
            gt_root=gt_root,
            selected_split_name=args.split_name,
            preset_name=args.preset,
            module_defaults=module_defaults,
            base_seed=args.seed,
            num_shards=args.num_shards,
            shard_index=args.shard_index,
        )
        (output_root / 'official_perturbation_index.json').write_text(json.dumps(index, indent=2, ensure_ascii=False), encoding='utf-8')
        for split_name, split_items in split_rows.items():
            (output_root / f'{split_name}.json').write_text(json.dumps(split_items, indent=2, ensure_ascii=False), encoding='utf-8')
        print(output_root / 'official_perturbation_index.json')
        print(json.dumps({
            'merge_only': True,
            'selected_sequence_count': len(items),
            'preset_name': args.preset,
            'module_count': len(module_defaults),
            'existing_item_count': index['total_item_count'],
            'missing_count': index['missing_count'],
        }, ensure_ascii=False))
        return

    built = 0
    skipped = 0
    rebuilt_corrupt = 0
    rows: list[dict[str, object]] = []
    split_rows: dict[str, list[dict[str, object]]] = {name: [] for name in OFFICIAL_SPLIT_NAMES}
    expected_payload_keys = {
        'sequence_id',
        'sequence_name',
        'camera_serial',
        'object_name',
        'object_mesh_path',
        'num_frames',
        'frame_ids',
        'K',
        'mano_shape',
        'hand_valid_mask',
        'object_valid_mask',
        'hand_pcd',
        'object_pcd',
        'input_cam_T_wrist',
        'input_mano_pose',
        'input_cam_T_object',
        'perturbation_name',
        'perturbation_params_json',
        'split_memberships_json',
        'seed',
        'source_gt_sequence_file',
        'preset_name',
    }

    def is_valid_npz(path: Path) -> bool:
        try:
            with np.load(path, allow_pickle=True) as existing:
                keys = set(existing.files)
            return expected_payload_keys.issubset(keys)
        except Exception:
            return False

    def write_npz_atomic(path: Path, payload: dict[str, object]) -> None:
        tmp_path = path.with_name(f'.{path.name}.tmp-{os.getpid()}')
        try:
            with tmp_path.open('wb') as fh:
                np.savez_compressed(fh, **payload)
            os.replace(tmp_path, path)
        finally:
            if tmp_path.exists():
                tmp_path.unlink()

    for item in items:
        sequence_id = str(item['sequence_id'])
        gt_path = Path(str(item['gt_sequence_file']))
        gt = load_gt_sequence(gt_path)
        split_memberships = list(item['split_memberships'])
        for module_name, params in module_defaults.items():
            out_path = output_root / f'{sequence_id}__{module_name}.npz'
            seed = stable_seed(args.seed, sequence_id, module_name)
            row = {
                'sequence_id': sequence_id,
                'preset_name': args.preset,
                'perturbation_name': module_name,
                'source_gt_sequence_file': str(gt_path),
                'perturbed_sequence_file': str(out_path),
                'split_memberships': split_memberships,
                'seed': seed,
            }
            needs_write = True
            if args.skip_existing and out_path.exists():
                if is_valid_npz(out_path):
                    row['status'] = 'skipped_existing'
                    skipped += 1
                    needs_write = False
                else:
                    out_path.unlink()
                    row['status'] = 'rebuilt_corrupt_existing'
                    rebuilt_corrupt += 1
            if needs_write:
                payload = build_perturbed_payload(gt, module_name, params, seed, split_memberships)
                payload['source_gt_sequence_file'] = np.array(str(gt_path))
                payload['preset_name'] = np.array(args.preset)
                write_npz_atomic(out_path, payload)
                if row.get('status') != 'rebuilt_corrupt_existing':
                    row['status'] = 'built'
                    built += 1
            rows.append(row)
            for split_name in split_memberships:
                split_rows[split_name].append({
                    'sequence_id': sequence_id,
                    'preset_name': args.preset,
                    'perturbation_name': module_name,
                    'source_gt_sequence_file': str(gt_path),
                    'perturbed_sequence_file': str(out_path),
                })

    index = {
        'generated_at_utc': datetime.now(timezone.utc).isoformat(),
        'gt_root': str(gt_root),
        'split_index': str(split_index_path),
        'output_root': str(output_root),
        'base_seed': args.seed,
        'selected_split_name': args.split_name,
        'num_shards': args.num_shards,
        'shard_index': args.shard_index,
        'selected_sequence_count': len(items),
        'preset_name': args.preset,
        'preset_params': module_defaults,
        'module_names': list(module_defaults.keys()),
        'built_count': built,
        'skipped_count': skipped,
        'rebuilt_corrupt_count': rebuilt_corrupt,
        'total_item_count': len(rows),
        'split_counts': {k: len(v) for k, v in split_rows.items()},
        'items': rows,
    }
    if not args.skip_index_write:
        (output_root / 'official_perturbation_index.json').write_text(json.dumps(index, indent=2, ensure_ascii=False), encoding='utf-8')
        for split_name, split_items in split_rows.items():
            (output_root / f'{split_name}.json').write_text(json.dumps(split_items, indent=2, ensure_ascii=False), encoding='utf-8')
        print(output_root / 'official_perturbation_index.json')
    print(json.dumps({
        'selected_split_name': args.split_name,
        'num_shards': args.num_shards,
        'shard_index': args.shard_index,
        'selected_sequence_count': len(items),
        'preset_name': args.preset,
        'module_count': len(module_defaults),
        'built_count': built,
        'skipped_count': skipped,
        'rebuilt_corrupt_count': rebuilt_corrupt,
    }, ensure_ascii=False))


if __name__ == '__main__':
    main()
