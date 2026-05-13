#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path



def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_runtime_dependencies() -> None:
    """Import heavy runtime dependencies lazily so --help works in a minimal clone."""
    global np, torch
    global reconstruct_hand_joints, reconstruct_hand_pcd, reconstruct_object_pcd_and_normals
    global PIOMModel, PIOMModelConfig, resolve_device
    if "np" in globals():
        return
    import numpy as _np
    import torch as _torch
    from piom.geometry.reconstruction import (
        reconstruct_hand_joints as _reconstruct_hand_joints,
        reconstruct_hand_pcd as _reconstruct_hand_pcd,
        reconstruct_object_pcd_and_normals as _reconstruct_object_pcd_and_normals,
    )
    from piom.models.piom_model import PIOMModel as _PIOMModel, PIOMModelConfig as _PIOMModelConfig
    from piom.training.train_piom import resolve_device as _resolve_device

    np = _np
    torch = _torch
    reconstruct_hand_joints = _reconstruct_hand_joints
    reconstruct_hand_pcd = _reconstruct_hand_pcd
    reconstruct_object_pcd_and_normals = _reconstruct_object_pcd_and_normals
    PIOMModel = _PIOMModel
    PIOMModelConfig = _PIOMModelConfig
    resolve_device = _resolve_device


def load_model(checkpoint: Path, device: torch.device) -> PIOMModel:
    payload = torch.load(checkpoint, map_location=device)
    state = payload["model_state_dict"] if isinstance(payload, dict) and "model_state_dict" in payload else payload
    model = PIOMModel(PIOMModelConfig()).to(device)
    model.load_state_dict(state)
    model.eval()
    return model


def load_parsed(parsed_sequence: Path) -> dict[str, np.ndarray]:
    data = np.load(parsed_sequence, allow_pickle=True)
    return {k: data[k] for k in data.files}


def truncate_parsed(parsed: dict[str, np.ndarray], max_seq_len: int) -> tuple[dict[str, np.ndarray], int]:
    num_frames = int(np.asarray(parsed["num_frames"]).item())
    if num_frames <= max_seq_len:
        return parsed, num_frames
    keep = max_seq_len
    temporal_keys = {
        "frame_ids",
        "cam_T_wrist",
        "mano_pose",
        "mano_shape",
        "hand_joints_3d",
        "hand_valid_mask",
        "hand_pcd",
        "cam_T_object",
        "object_valid_mask",
        "object_pcd",
        "depth_valid_mask",
    }
    out = dict(parsed)
    for key in temporal_keys:
        if key not in out:
            continue
        arr = np.asarray(out[key])
        if arr.ndim == 0:
            continue
        if arr.shape[0] != num_frames:
            continue
        out[key] = arr[:keep]
    out["num_frames"] = np.asarray(keep, dtype=np.int32)
    return out, num_frames


def _mean_jerk(seq: np.ndarray) -> float:
    if seq.shape[0] < 4:
        return 0.0
    jerk = seq[3:] - 3 * seq[2:-1] + 3 * seq[1:-2] - seq[:-3]
    return float(np.linalg.norm(jerk, axis=-1).mean())


def _subsample(points: np.ndarray, n: int) -> np.ndarray:
    if len(points) <= n:
        return points
    idx = np.linspace(0, len(points) - 1, n).round().astype(int)
    return points[idx]


def _mean_min_hand_object_distance(hand_pcd: np.ndarray, object_pcd: np.ndarray, valid_mask: np.ndarray) -> float:
    valid_idx = np.where(valid_mask)[0]
    if len(valid_idx) == 0:
        return 0.0
    values = []
    for idx in valid_idx:
        hand = _subsample(hand_pcd[idx], 192)
        obj = _subsample(object_pcd[idx], 384)
        diff = hand[:, None, :] - obj[None, :, :]
        values.append(float(np.sqrt((diff * diff).sum(axis=-1)).min()))
    return float(np.mean(values)) if values else 0.0


def _pose_jump_ratio(trans: np.ndarray, valid_mask: np.ndarray) -> float:
    valid_idx = np.where(valid_mask)[0]
    if len(valid_idx) < 3:
        return 0.0
    seq = trans[valid_idx]
    jumps = np.linalg.norm(seq[1:] - seq[:-1], axis=-1)
    median = float(np.median(jumps))
    if median <= 1e-8:
        return 0.0
    threshold = max(0.02, 3.0 * median)
    return float(np.mean(jumps > threshold))


def build_batch(parsed: dict[str, np.ndarray], device: torch.device) -> dict[str, object]:
    batch = {
        "input_cam_T_wrist": torch.from_numpy(np.asarray(parsed["cam_T_wrist"], dtype=np.float32)).unsqueeze(0).to(device),
        "input_mano_pose": torch.from_numpy(np.asarray(parsed["mano_pose"], dtype=np.float32)).unsqueeze(0).to(device),
        "input_cam_T_object": torch.from_numpy(np.asarray(parsed["cam_T_object"], dtype=np.float32)).unsqueeze(0).to(device),
        "input_hand_pcd": torch.from_numpy(np.asarray(parsed["hand_pcd"], dtype=np.float32)).unsqueeze(0).to(device),
        "input_object_pcd": torch.from_numpy(np.asarray(parsed["object_pcd"], dtype=np.float32)).unsqueeze(0).to(device),
        "time_mask": torch.ones((1, int(parsed["num_frames"])), dtype=torch.bool, device=device),
        "target_mano_shape": torch.from_numpy(np.asarray(parsed["mano_shape"], dtype=np.float32)).unsqueeze(0).to(device),
        "object_mesh_path": [str(np.asarray(parsed["object_mesh_path"]).item())],
    }
    return batch


def run_infer(parsed_sequence: Path, checkpoint: Path, output_npz: Path, device_name: str) -> dict[str, object]:
    load_runtime_dependencies()
    parsed = load_parsed(parsed_sequence)
    device = resolve_device(device_name)
    model = load_model(checkpoint, device)
    parsed, original_num_frames = truncate_parsed(parsed, PIOMModelConfig().max_seq_len)
    batch = build_batch(parsed, device)

    with torch.no_grad():
        pred = model(batch)
        pred_hand_pcd = reconstruct_hand_pcd(pred["cam_T_wrist"], pred["mano_pose"], batch["target_mano_shape"])
        pred_hand_joints = reconstruct_hand_joints(pred["cam_T_wrist"], pred["mano_pose"], batch["target_mano_shape"])
        pred_object_pcd, _ = reconstruct_object_pcd_and_normals(pred["cam_T_object"], batch["object_mesh_path"])

    output_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_npz,
        sequence_id=np.asarray(parsed["sequence_id"]),
        object_name=np.asarray(parsed["object_name"]),
        frame_ids=np.asarray(parsed["frame_ids"], dtype=np.int32),
        input_cam_T_wrist=np.asarray(parsed["cam_T_wrist"], dtype=np.float32),
        input_mano_pose=np.asarray(parsed["mano_pose"], dtype=np.float32),
        input_cam_T_object=np.asarray(parsed["cam_T_object"], dtype=np.float32),
        input_hand_joints_3d=np.asarray(parsed["hand_joints_3d"], dtype=np.float32),
        input_hand_pcd=np.asarray(parsed["hand_pcd"], dtype=np.float32),
        input_object_pcd=np.asarray(parsed["object_pcd"], dtype=np.float32),
        input_hand_valid_mask=np.asarray(parsed["hand_valid_mask"], dtype=bool),
        input_object_valid_mask=np.asarray(parsed["object_valid_mask"], dtype=bool),
        input_depth_valid_mask=np.asarray(parsed["depth_valid_mask"], dtype=bool),
        pred_cam_T_wrist=pred["cam_T_wrist"][0].detach().cpu().numpy().astype(np.float32),
        pred_mano_pose=pred["mano_pose"][0].detach().cpu().numpy().astype(np.float32),
        pred_cam_T_object=pred["cam_T_object"][0].detach().cpu().numpy().astype(np.float32),
        pred_hand_pcd=pred_hand_pcd[0].detach().cpu().numpy().astype(np.float32),
        pred_hand_joints=pred_hand_joints[0].detach().cpu().numpy().astype(np.float32),
        pred_object_pcd=pred_object_pcd[0].detach().cpu().numpy().astype(np.float32),
        checkpoint=np.array(str(checkpoint)),
        truncated_from_num_frames=np.array(original_num_frames, dtype=np.int32),
        generated_at_utc=np.array(utc_now()),
    )
    summary = {
        "sequence_id": str(np.asarray(parsed["sequence_id"]).item()),
        "object_name": str(np.asarray(parsed["object_name"]).item()),
        "num_frames": int(np.asarray(parsed["num_frames"]).item()),
        "original_num_frames": int(original_num_frames),
        "device": str(device),
        "checkpoint": str(checkpoint),
        "output_npz": str(output_npz),
    }
    print(json.dumps(summary, ensure_ascii=False))
    return summary


def run_proxy(prediction_npz: Path, output_json: Path) -> dict[str, object]:
    load_runtime_dependencies()
    pred = np.load(prediction_npz, allow_pickle=True)
    hand_valid = np.asarray(pred["input_hand_valid_mask"], dtype=bool)
    object_valid = np.asarray(pred["input_object_valid_mask"], dtype=bool)
    paired_valid = hand_valid & object_valid

    before_hand = np.asarray(pred["input_hand_joints_3d"], dtype=np.float32).reshape(len(hand_valid), -1)
    after_hand = np.asarray(pred["pred_hand_joints"], dtype=np.float32).reshape(len(hand_valid), -1)
    before_obj = np.asarray(pred["input_cam_T_object"], dtype=np.float32)[:, :3, 3]
    after_obj = np.asarray(pred["pred_cam_T_object"], dtype=np.float32)[:, :3, 3]

    payload = {
        "sequence_id": str(np.asarray(pred["sequence_id"]).item()),
        "object_name": str(np.asarray(pred["object_name"]).item()),
        "num_frames": int(len(hand_valid)),
        "valid_frame_ratio": float(paired_valid.mean()) if len(paired_valid) else 0.0,
        "before_jk_hand_mm": _mean_jerk(before_hand[np.where(hand_valid)[0]]) * 1000.0 if hand_valid.any() else 0.0,
        "after_jk_hand_mm": _mean_jerk(after_hand[np.where(hand_valid)[0]]) * 1000.0 if hand_valid.any() else 0.0,
        "before_jk_object_mm": _mean_jerk(before_obj[np.where(object_valid)[0]]) * 1000.0 if object_valid.any() else 0.0,
        "after_jk_object_mm": _mean_jerk(after_obj[np.where(object_valid)[0]]) * 1000.0 if object_valid.any() else 0.0,
        "before_hand_object_min_distance_mm": _mean_min_hand_object_distance(
            np.asarray(pred["input_hand_pcd"], dtype=np.float32),
            np.asarray(pred["input_object_pcd"], dtype=np.float32),
            paired_valid,
        ) * 1000.0,
        "after_hand_object_min_distance_mm": _mean_min_hand_object_distance(
            np.asarray(pred["pred_hand_pcd"], dtype=np.float32),
            np.asarray(pred["pred_object_pcd"], dtype=np.float32),
            paired_valid,
        ) * 1000.0,
        "before_pose_jump_ratio": _pose_jump_ratio(before_obj, object_valid),
        "after_pose_jump_ratio": _pose_jump_ratio(after_obj, object_valid),
        "generated_at_utc": utc_now(),
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False))
    return payload


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Run PIOM inference or proxy stats on a single parsed sequence")
    sub = ap.add_subparsers(dest="cmd", required=True)

    infer = sub.add_parser("infer")
    infer.add_argument("--parsed_sequence", required=True)
    infer.add_argument("--checkpoint", required=True)
    infer.add_argument("--output_npz", required=True)
    infer.add_argument("--device", default="auto")

    proxy = sub.add_parser("proxy")
    proxy.add_argument("--prediction_npz", required=True)
    proxy.add_argument("--output_json", required=True)
    return ap


def main() -> None:
    args = build_parser().parse_args()
    if args.cmd == "infer":
        run_infer(
            parsed_sequence=Path(args.parsed_sequence).resolve(),
            checkpoint=Path(args.checkpoint).resolve(),
            output_npz=Path(args.output_npz).resolve(),
            device_name=args.device,
        )
    elif args.cmd == "proxy":
        run_proxy(
            prediction_npz=Path(args.prediction_npz).resolve(),
            output_json=Path(args.output_json).resolve(),
        )
    else:
        raise RuntimeError(f"unsupported cmd: {args.cmd}")


if __name__ == "__main__":
    main()
