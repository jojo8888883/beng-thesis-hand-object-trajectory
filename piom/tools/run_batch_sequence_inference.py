#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from piom.tools.run_single_sequence_inference import build_batch, load_model, load_parsed, load_runtime_dependencies, run_proxy, truncate_parsed


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def prepare_runtime_dependencies() -> None:
    """Import heavy runtime dependencies lazily so --help works in a minimal clone."""
    global np, torch
    global reconstruct_hand_joints, reconstruct_hand_pcd, reconstruct_object_pcd_and_normals
    global PIOMModelConfig, resolve_device
    if "np" in globals():
        return
    load_runtime_dependencies()
    from piom.tools import run_single_sequence_inference as single_runtime

    np = single_runtime.np
    torch = single_runtime.torch
    reconstruct_hand_joints = single_runtime.reconstruct_hand_joints
    reconstruct_hand_pcd = single_runtime.reconstruct_hand_pcd
    reconstruct_object_pcd_and_normals = single_runtime.reconstruct_object_pcd_and_normals
    PIOMModelConfig = single_runtime.PIOMModelConfig
    resolve_device = single_runtime.resolve_device


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Run PIOM inference over a batch of parsed sequences with one model load")
    ap.add_argument("--parsed_list", required=True, help="Text file with one parsed sequence .npz path per line")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--output_root", required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--proxy_output_root", default="")
    ap.add_argument("--summary_path", default="")
    return ap.parse_args()


def save_prediction_npz(
    *,
    parsed: dict[str, np.ndarray],
    checkpoint: Path,
    output_npz: Path,
    original_num_frames: int,
    pred: dict[str, torch.Tensor],
    pred_hand_pcd: torch.Tensor,
    pred_hand_joints: torch.Tensor,
    pred_object_pcd: torch.Tensor,
) -> None:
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


def infer_one(
    *,
    model,
    device: torch.device,
    checkpoint: Path,
    parsed_sequence: Path,
    output_npz: Path,
    proxy_output_root: Path | None,
) -> dict[str, object]:
    parsed = load_parsed(parsed_sequence)
    parsed, original_num_frames = truncate_parsed(parsed, PIOMModelConfig().max_seq_len)
    batch = build_batch(parsed, device)

    with torch.no_grad():
        pred = model(batch)
        pred_hand_pcd = reconstruct_hand_pcd(pred["cam_T_wrist"], pred["mano_pose"], batch["target_mano_shape"])
        pred_hand_joints = reconstruct_hand_joints(pred["cam_T_wrist"], pred["mano_pose"], batch["target_mano_shape"])
        pred_object_pcd, _ = reconstruct_object_pcd_and_normals(pred["cam_T_object"], batch["object_mesh_path"])

    save_prediction_npz(
        parsed=parsed,
        checkpoint=checkpoint,
        output_npz=output_npz,
        original_num_frames=original_num_frames,
        pred=pred,
        pred_hand_pcd=pred_hand_pcd,
        pred_hand_joints=pred_hand_joints,
        pred_object_pcd=pred_object_pcd,
    )

    item = {
        "parsed_sequence": str(parsed_sequence),
        "output_npz": str(output_npz),
        "sequence_id": str(np.asarray(parsed["sequence_id"]).item()),
        "object_name": str(np.asarray(parsed["object_name"]).item()),
        "num_frames": int(np.asarray(parsed["num_frames"]).item()),
        "original_num_frames": int(original_num_frames),
        "status": "done",
    }
    if proxy_output_root is not None:
        proxy_output_root.mkdir(parents=True, exist_ok=True)
        proxy_json = proxy_output_root / f"{parsed_sequence.stem}.json"
        run_proxy(output_npz, proxy_json)
        item["proxy_json"] = str(proxy_json)
    return item


def main() -> None:
    args = parse_args()
    prepare_runtime_dependencies()
    parsed_list = Path(args.parsed_list).resolve()
    if not parsed_list.exists():
        raise FileNotFoundError(f"missing parsed list: {parsed_list}")
    parsed_sequences = [Path(line.strip()).resolve() for line in parsed_list.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not parsed_sequences:
        raise RuntimeError(f"empty parsed list: {parsed_list}")

    checkpoint = Path(args.checkpoint).resolve()
    output_root = Path(args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    proxy_output_root = Path(args.proxy_output_root).resolve() if args.proxy_output_root else None

    device = resolve_device(args.device)
    model = load_model(checkpoint, device)

    items: list[dict[str, object]] = []
    failed = 0
    for parsed_sequence in parsed_sequences:
        output_npz = output_root / f"{parsed_sequence.stem}.npz"
        try:
            items.append(
                infer_one(
                    model=model,
                    device=device,
                    checkpoint=checkpoint,
                    parsed_sequence=parsed_sequence,
                    output_npz=output_npz,
                    proxy_output_root=proxy_output_root,
                )
            )
        except Exception as exc:
            failed += 1
            items.append(
                {
                    "parsed_sequence": str(parsed_sequence),
                    "output_npz": str(output_npz),
                    "status": "failed",
                    "reason": str(exc),
                }
            )

    summary = {
        "generated_at_utc": utc_now(),
        "parsed_count": len(parsed_sequences),
        "failed_count": failed,
        "device": str(device),
        "checkpoint": str(checkpoint),
        "items": items,
    }
    if args.summary_path:
        summary_path = Path(args.summary_path).resolve()
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"parsed_count": len(parsed_sequences), "failed_count": failed, "device": str(device)}, ensure_ascii=False))
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
