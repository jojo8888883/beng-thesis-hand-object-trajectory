#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "runs" / "generated_video_smoke"
DEFAULT_ANCHOR_FRAMES = (0, 20, 40, 60, 80, 100, 120, 149)
HAMER_DEFAULT_FOCAL_LENGTH = 5000.0
HAMER_IMAGE_SIZE = 256.0


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def frame_idx_from_name(name: str) -> int | None:
    m = re.search(r"(\d+)", name)
    return int(m.group(1)) if m else None


def list_rgb_frames(rgb_dir: Path) -> list[tuple[int, Path]]:
    items = []
    for p in sorted(rgb_dir.glob("*.png")):
        idx = frame_idx_from_name(p.stem)
        if idx is not None:
            items.append((idx, p))
    if not items:
        raise RuntimeError(f"no rgb png frames found under: {rgb_dir}")
    return items


def load_cam_k(path: Path) -> np.ndarray:
    K = np.loadtxt(path, dtype=np.float32)
    if K.shape != (3, 3):
        raise ValueError(f"cam_K must be 3x3, got {K.shape} from {path}")
    return K


def read_rgb(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"failed to read image: {path}")
    return img


def ensure_clean_dir(path: Path) -> None:
    if path.exists():
        for child in sorted(path.rglob("*"), reverse=True):
            if child.is_file() or child.is_symlink():
                child.unlink()
            elif child.is_dir():
                child.rmdir()
    path.mkdir(parents=True, exist_ok=True)


def ensure_symlink(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() and dst.resolve() == src.resolve():
        return
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    dst.symlink_to(src)


def parse_anchor_frames(text: str) -> list[int]:
    return [int(x.strip()) for x in text.split(",") if x.strip()]


def resolve_mesh_path(cad_info_path: Path) -> Path:
    raw = cad_info_path.read_text(encoding="utf-8").strip()
    raw_path = Path(raw)
    candidates = []
    if raw_path.is_absolute():
        candidates.append(raw_path)
    else:
        candidates.append((cad_info_path.parent / raw_path).resolve())
        candidates.append((REPO_ROOT / raw_path).resolve())
    for candidate in candidates:
        if not candidate.exists():
            continue
        if candidate.is_file():
            return candidate
        preferred = candidate / "textured_simple.obj"
        if preferred.exists():
            return preferred
        obj_files = sorted(candidate.glob("*.obj"))
        if obj_files:
            return obj_files[0]
    raise FileNotFoundError(f"unable to resolve mesh path from {cad_info_path}: {raw!r}")


def object_name_from_mesh(mesh_path: Path) -> str:
    return mesh_path.parent.name


def infer_background_mask(img_bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    bg = (
        (hsv[:, :, 0] >= 35)
        & (hsv[:, :, 0] <= 95)
        & (hsv[:, :, 1] >= 25)
        & (hsv[:, :, 2] >= 25)
    ).astype(np.uint8) * 255
    kernel = np.ones((7, 7), dtype=np.uint8)
    bg = cv2.morphologyEx(bg, cv2.MORPH_OPEN, kernel)
    bg = cv2.morphologyEx(bg, cv2.MORPH_CLOSE, kernel)
    return bg > 0


def connected_components(mask: np.ndarray) -> list[dict[str, object]]:
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    items: list[dict[str, object]] = []
    for label in range(1, num_labels):
        x, y, w, h, area = stats[label]
        items.append(
            {
                "label": label,
                "x": int(x),
                "y": int(y),
                "w": int(w),
                "h": int(h),
                "area": int(area),
                "touches_border": bool(x == 0 or y == 0 or x + w >= mask.shape[1] or y + h >= mask.shape[0]),
                "mask": labels == label,
            }
        )
    return items


def expand_box(box: tuple[int, int, int, int], image_size: tuple[int, int], scale: float) -> list[float]:
    x0, y0, x1, y1 = box
    h, w = image_size
    cx = (x0 + x1) / 2.0
    cy = (y0 + y1) / 2.0
    bw = (x1 - x0) * scale
    bh = (y1 - y0) * scale
    x0 = max(0.0, cx - bw / 2.0)
    y0 = max(0.0, cy - bh / 2.0)
    x1 = min(float(w - 1), cx + bw / 2.0)
    y1 = min(float(h - 1), cy + bh / 2.0)
    return [float(x0), float(y0), float(x1), float(y1)]


def detect_hand_bbox(img_bgr: np.ndarray, expand_scale: float, hand_side: str) -> list[float] | None:
    bg = infer_background_mask(img_bgr)
    fg = (~bg).astype(np.uint8)
    kernel = np.ones((9, 9), dtype=np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, kernel)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kernel)
    comps = connected_components(fg)
    image_h, image_w = img_bgr.shape[:2]
    border_items = []
    for c in comps:
        if (not c["touches_border"]) or c["area"] < 1200:
            continue
        center_x = c["x"] + c["w"] / 2.0
        if hand_side == "right" and center_x < 0.45 * image_w:
            continue
        if hand_side == "left" and center_x > 0.55 * image_w:
            continue
        border_items.append(c)
    if not border_items:
        return None
    if hand_side == "right":
        chosen = max(border_items, key=lambda c: (int(c["x"] + c["w"] >= image_w - 2), c["area"], c["h"]))
    else:
        chosen = max(border_items, key=lambda c: (int(c["x"] <= 1), c["area"], c["h"]))
    x0, y0 = chosen["x"], chosen["y"]
    x1 = chosen["x"] + chosen["w"] - 1
    y1 = chosen["y"] + chosen["h"] - 1
    return expand_box((x0, y0, x1, y1), img_bgr.shape[:2], expand_scale)


def detect_object_mask(img_bgr: np.ndarray) -> np.ndarray:
    bg = infer_background_mask(img_bgr)
    fg = (~bg).astype(np.uint8)
    kernel = np.ones((7, 7), dtype=np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, kernel)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kernel)
    comps = connected_components(fg)
    center_items = [c for c in comps if (not c["touches_border"]) and c["area"] >= 300]
    chosen_pool = center_items if center_items else comps
    if not chosen_pool:
        raise RuntimeError("failed to detect any foreground component for object mask")
    chosen = max(chosen_pool, key=lambda c: c["area"])
    return chosen["mask"].astype(np.uint8) * 255


def interpolate_bboxes(valid_anchors: dict[int, list[float]], frame_ids: list[int]) -> dict[int, list[float]]:
    if not valid_anchors:
        raise RuntimeError("no valid hand anchor boxes detected")
    ordered = sorted((int(k), np.asarray(v, dtype=np.float32)) for k, v in valid_anchors.items())
    out: dict[int, list[float]] = {}
    for (f0, b0), (f1, b1) in zip(ordered[:-1], ordered[1:]):
        span = max(1, f1 - f0)
        for frame_id in frame_ids:
            if frame_id < f0 or frame_id > f1:
                continue
            alpha = float(frame_id - f0) / float(span)
            box = (1.0 - alpha) * b0 + alpha * b1
            out[frame_id] = [float(x) for x in box.tolist()]
    if len(ordered) == 1:
        frame_id, box = ordered[0]
        out[frame_id] = [float(x) for x in box.tolist()]
    else:
        first_frame, first_box = ordered[0]
        last_frame, last_box = ordered[-1]
        out[first_frame] = [float(x) for x in first_box.tolist()]
        out[last_frame] = [float(x) for x in last_box.tolist()]
    return out


def rotmat_to_axis_angle(rotmat: np.ndarray) -> np.ndarray:
    rotvec, _ = cv2.Rodrigues(rotmat.astype(np.float64))
    return rotvec.reshape(3).astype(np.float32)


def load_hamer_pred_item(raw_path: Path) -> dict:
    raw = np.load(raw_path, allow_pickle=True)
    if "pred_dump" not in raw.files:
        raise KeyError(f"expected pred_dump in {raw_path}, got {list(raw.files)}")
    pred_dump = raw["pred_dump"]
    if len(pred_dump) == 0:
        raise ValueError(f"empty pred_dump in {raw_path}")
    item = pred_dump[0]
    if hasattr(item, "item") and not isinstance(item, dict):
        item = item.item()
    if not isinstance(item, dict):
        raise TypeError(f"pred_dump[0] is not dict-like in {raw_path}: {type(item)}")
    return item


def convert_hamer_full_cam_to_metric(pred_cam_t_full: np.ndarray, K: np.ndarray, image_width: int, image_height: int) -> tuple[np.ndarray, float, float]:
    metric_cam_t = np.asarray(pred_cam_t_full, dtype=np.float32).reshape(3).copy()
    scaled_focal_length = float(HAMER_DEFAULT_FOCAL_LENGTH / HAMER_IMAGE_SIZE * max(image_width, image_height))
    camera_focal_metric = float((float(K[0, 0]) + float(K[1, 1])) / 2.0)
    metric_cam_t[2] = metric_cam_t[2] * (camera_focal_metric / scaled_focal_length)
    return metric_cam_t, scaled_focal_length, camera_focal_metric


def load_obj_vertices(mesh_path: Path) -> np.ndarray:
    verts: list[list[float]] = []
    with mesh_path.open("r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if not line.startswith("v "):
                continue
            parts = line.strip().split()
            if len(parts) >= 4:
                verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
    if not verts:
        raise RuntimeError(f"no obj vertices parsed from {mesh_path}")
    return np.asarray(verts, dtype=np.float32)


def cmd_prepare_hand_scene(args: argparse.Namespace) -> None:
    clip_dir = Path(args.clip_dir).resolve()
    rgb_dir = clip_dir / "rgb"
    cam_k_path = clip_dir / "cam_K.txt"
    output_dir = Path(args.output_dir).resolve()
    ensure_clean_dir(output_dir)
    ensure_symlink(rgb_dir, output_dir / "rgb")

    frames = list_rgb_frames(rgb_dir)
    frame_ids = [idx for idx, _ in frames]
    image = read_rgb(frames[0][1])
    image_height, image_width = image.shape[:2]
    anchor_frames = args.anchor_frames if args.anchor_frames else list(DEFAULT_ANCHOR_FRAMES)

    anchor_debug: dict[str, object] = {}
    valid_anchors: dict[int, list[float]] = {}
    for frame_id in anchor_frames:
        img_path = rgb_dir / f"frame_{frame_id:06d}.png"
        if not img_path.exists():
            anchor_debug[str(frame_id)] = {"status": "missing_frame"}
            continue
        bbox = detect_hand_bbox(read_rgb(img_path), expand_scale=args.bbox_expand, hand_side=args.hand_side)
        if bbox is None:
            anchor_debug[str(frame_id)] = {"status": "no_hand_detected"}
            continue
        anchor_debug[str(frame_id)] = {"status": "ok", "bbox": bbox}
        valid_anchors[frame_id] = bbox

    bbox_map = interpolate_bboxes(valid_anchors, frame_ids)
    bbox_json = {f"frame_{frame_id:06d}.png": bbox for frame_id, bbox in sorted(bbox_map.items())}
    side_json = {name: args.hand_side for name in bbox_json.keys()}

    (output_dir / "bbox.json").write_text(json.dumps(bbox_json, indent=2, ensure_ascii=False), encoding="utf-8")
    (output_dir / "side.json").write_text(json.dumps(side_json, indent=2, ensure_ascii=False), encoding="utf-8")

    manifest = {
        "source_dataset": "GeneratedVideo",
        "sequence_id": clip_dir.name,
        "sequence_name": clip_dir.name,
        "camera_serial": "generated_camera",
        "frame_ids": frame_ids,
        "num_frames": len(frame_ids),
        "image_width": int(image_width),
        "image_height": int(image_height),
        "hand_side": args.hand_side,
        "rgb_dir": str((output_dir / "rgb").resolve()),
        "bbox_file": "bbox.json",
        "side_file": "side.json",
        "bbox_source": "generated_video_border_component_anchor_interp",
        "side_source": "generated_video_default_fixed_side",
        "valid_bbox_frames": len(bbox_json),
        "anchor_frames": list(anchor_frames),
        "source_clip_dir": str(clip_dir),
        "source_cam_k_file": str(cam_k_path),
        "generated_at_utc": utc_now(),
    }
    (output_dir / "scene_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    (output_dir / "anchor_debug.json").write_text(json.dumps(anchor_debug, indent=2, ensure_ascii=False), encoding="utf-8")
    print(output_dir)
    print(json.dumps({"valid_bbox_frames": len(bbox_json), "hand_side": args.hand_side}, ensure_ascii=False))


def cmd_export_hand_sequence(args: argparse.Namespace) -> None:
    scene_dir = Path(args.scene_dir).resolve()
    output_file = Path(args.output_file).resolve()
    manifest = json.loads((scene_dir / "scene_manifest.json").read_text(encoding="utf-8"))
    clip_dir = Path(manifest["source_clip_dir"]).resolve()
    K = load_cam_k(Path(manifest["source_cam_k_file"]))
    frame_ids = [int(x) for x in manifest["frame_ids"]]
    num_frames = len(frame_ids)
    image_width = int(manifest["image_width"])
    image_height = int(manifest["image_height"])

    cam_T_wrist = np.repeat(np.eye(4, dtype=np.float32)[None, :, :], num_frames, axis=0)
    mano_pose = np.zeros((num_frames, 48), dtype=np.float32)
    mano_shape = np.zeros((num_frames, 10), dtype=np.float32)
    hand_joints_3d = np.zeros((num_frames, 21, 3), dtype=np.float32)
    hand_pcd = np.zeros((num_frames, 778, 3), dtype=np.float32)
    hand_valid_mask = np.zeros((num_frames,), dtype=bool)
    raw_pred_cam_t_full = np.zeros((num_frames, 3), dtype=np.float32)

    hamer_scaled_focal_length = float(HAMER_DEFAULT_FOCAL_LENGTH / HAMER_IMAGE_SIZE * max(image_width, image_height))
    camera_focal_metric = float((float(K[0, 0]) + float(K[1, 1])) / 2.0)
    camera_z_scale = float(camera_focal_metric / hamer_scaled_focal_length)

    raw_dir = scene_dir / "hamer_raw_output"
    for i, frame_id in enumerate(frame_ids):
        raw_path = raw_dir / f"frame_{frame_id:06d}_raw.npz"
        if not raw_path.exists():
            continue
        item = load_hamer_pred_item(raw_path)
        pred_mano_params = item.get("pred_mano_params")
        if not isinstance(pred_mano_params, dict) or "pred_keypoints_3d" not in item:
            continue

        global_orient = np.asarray(pred_mano_params["global_orient"], dtype=np.float32).reshape(-1, 3, 3)
        hand_pose_rotmats = np.asarray(pred_mano_params["hand_pose"], dtype=np.float32).reshape(-1, 3, 3)
        betas = np.asarray(pred_mano_params["betas"], dtype=np.float32).reshape(-1)[:10]
        pred_cam_t_full = np.asarray(item["pred_cam_t_full"], dtype=np.float32).reshape(3)
        metric_cam_t, _, _ = convert_hamer_full_cam_to_metric(pred_cam_t_full, K, image_width, image_height)
        pred_vertices = np.asarray(item["pred_vertices"], dtype=np.float32).reshape(-1, 3)
        pred_keypoints_3d = np.asarray(item["pred_keypoints_3d"], dtype=np.float32).reshape(-1, 3)

        pose_aa = np.concatenate(
            [rotmat_to_axis_angle(global_orient[0])] + [rotmat_to_axis_angle(x) for x in hand_pose_rotmats],
            axis=0,
        )

        cam_T_wrist[i, :3, :3] = global_orient[0]
        cam_T_wrist[i, :3, 3] = metric_cam_t / 1000.0
        mano_pose[i] = pose_aa
        mano_shape[i] = betas
        hand_joints_3d[i] = pred_keypoints_3d + metric_cam_t[None, :]
        hand_pcd[i] = pred_vertices + metric_cam_t[None, :]
        hand_valid_mask[i] = True
        raw_pred_cam_t_full[i] = pred_cam_t_full

    output_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_file,
        sequence_id=np.array(manifest["sequence_id"]),
        sequence_name=np.array(manifest["sequence_name"]),
        camera_serial=np.array(manifest["camera_serial"]),
        frame_ids=np.array(frame_ids, dtype=np.int32),
        num_frames=np.array(num_frames, dtype=np.int32),
        cam_T_wrist=cam_T_wrist,
        mano_pose=mano_pose,
        mano_shape=mano_shape,
        hand_joints_3d=hand_joints_3d,
        hand_pcd=hand_pcd,
        hand_valid_mask=hand_valid_mask,
        mano_side=np.array(manifest["hand_side"]),
        raw_pred_cam_t_full=raw_pred_cam_t_full,
        camera_K=K,
        hamer_scaled_focal_length=np.array(hamer_scaled_focal_length, dtype=np.float32),
        camera_focal_metric=np.array(camera_focal_metric, dtype=np.float32),
        camera_z_scale=np.array(camera_z_scale, dtype=np.float32),
        cam_t_conversion=np.array("keep_xy_rescale_z_by_camera_focal_over_hamer_scaled_focal"),
        source_scene_dir=np.array(str(scene_dir)),
        source_clip_dir=np.array(str(clip_dir)),
        source_bbox_file=np.array(str(scene_dir / manifest["bbox_file"])),
        source_side_file=np.array(str(scene_dir / manifest["side_file"])),
        generated_at_utc=np.array(utc_now()),
    )
    print(output_file)
    print(json.dumps({"valid_hand_frames": int(hand_valid_mask.sum()), "camera_z_scale": camera_z_scale}, ensure_ascii=False))


def cmd_prepare_fp_scene(args: argparse.Namespace) -> None:
    clip_dir = Path(args.clip_dir).resolve()
    rgb_src = clip_dir / "rgb"
    depth_src = clip_dir / "depth_000000.png"
    cam_k_src = clip_dir / "cam_K.txt"
    mesh_path = resolve_mesh_path(clip_dir / "cad.info")
    object_name = object_name_from_mesh(mesh_path)
    output_dir = Path(args.output_dir).resolve()
    rgb_dir = output_dir / "rgb"
    depth_dir = output_dir / "depth"
    mask_dir = output_dir / "masks"

    for p in [rgb_dir, depth_dir, mask_dir]:
        ensure_clean_dir(p)

    frames = list_rgb_frames(rgb_src)
    frame_ids = [idx for idx, _ in frames]
    first_rgb = read_rgb(frames[0][1])
    first_mask = detect_object_mask(first_rgb)
    first_visible_idx = 0
    first_visible_frame = frame_ids[0]
    scene_frame_ids = frame_ids[first_visible_idx:]

    for frame_id, src_rgb in frames:
        if frame_id not in scene_frame_ids:
            continue
        ensure_symlink(src_rgb, rgb_dir / f"{frame_id:06d}.png")
        ensure_symlink(depth_src, depth_dir / f"{frame_id:06d}.png")

    mask_path = mask_dir / f"{first_visible_frame:06d}.png"
    if not cv2.imwrite(str(mask_path), first_mask):
        raise RuntimeError(f"failed to write mask: {mask_path}")
    ensure_symlink(cam_k_src, output_dir / "cam_K.txt")
    (output_dir / "cad.info").write_text(str(mesh_path), encoding="utf-8")

    manifest = {
        "source_dataset": "GeneratedVideo",
        "sequence_id": clip_dir.name,
        "sequence_name": clip_dir.name,
        "camera_serial": "generated_camera",
        "object_id": -1,
        "object_name": object_name,
        "mesh_path": str(mesh_path),
        "full_num_frames": len(frame_ids),
        "scene_num_frames": len(scene_frame_ids),
        "full_frame_ids": frame_ids,
        "scene_frame_ids": scene_frame_ids,
        "first_visible_frame_id": int(first_visible_frame),
        "scene_start_index": int(first_visible_idx),
        "rgb_dir": str(rgb_dir),
        "depth_dir": str(depth_dir),
        "mask_dir": str(mask_dir),
        "first_mask_source": "generated_video_auto_background_first_frame",
        "source_clip_dir": str(clip_dir),
        "notes": "Depth frames are repeated from depth_000000.png for generated-video smoke-test bridging only.",
        "generated_at_utc": utc_now(),
    }
    (output_dir / "scene_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(output_dir)
    print(json.dumps({"scene_num_frames": len(scene_frame_ids), "object_name": object_name}, ensure_ascii=False))


def cmd_export_object_sequence(args: argparse.Namespace) -> None:
    scene_dir = Path(args.scene_dir).resolve()
    output_file = Path(args.output_file).resolve()
    manifest = json.loads((scene_dir / "scene_manifest.json").read_text(encoding="utf-8"))
    raw_dir = scene_dir / "foundationpose_raw_output" / "ob_in_cam"
    full_frame_ids = [int(x) for x in manifest["full_frame_ids"]]
    scene_frame_ids = [int(x) for x in manifest["scene_frame_ids"]]
    frame_to_index = {frame_id: idx for idx, frame_id in enumerate(full_frame_ids)}
    num_frames = len(full_frame_ids)

    cam_T_object = np.repeat(np.eye(4, dtype=np.float32)[None, :, :], num_frames, axis=0)
    object_valid_mask = np.zeros((num_frames,), dtype=bool)
    for frame_id in scene_frame_ids:
        pose_path = raw_dir / f"{frame_id:06d}.txt"
        if not pose_path.exists():
            continue
        pose = np.loadtxt(pose_path).reshape(4, 4).astype(np.float32)
        out_idx = frame_to_index[frame_id]
        cam_T_object[out_idx] = pose
        object_valid_mask[out_idx] = True

    output_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_file,
        sequence_id=np.array(manifest["sequence_id"]),
        sequence_name=np.array(manifest["sequence_name"]),
        camera_serial=np.array(manifest["camera_serial"]),
        object_id=np.array(-1, dtype=np.int32),
        object_name=np.array(manifest["object_name"]),
        object_mesh_path=np.array(manifest["mesh_path"]),
        frame_ids=np.array(full_frame_ids, dtype=np.int32),
        scene_frame_ids=np.array(scene_frame_ids, dtype=np.int32),
        num_frames=np.array(num_frames, dtype=np.int32),
        scene_num_frames=np.array(len(scene_frame_ids), dtype=np.int32),
        cam_T_object=cam_T_object,
        object_valid_mask=object_valid_mask,
        source_scene_dir=np.array(str(scene_dir)),
        source_raw_dir=np.array(str(raw_dir)),
        first_mask_source=np.array(manifest["first_mask_source"]),
        first_visible_frame_id=np.array(int(manifest["first_visible_frame_id"]), dtype=np.int32),
        generated_at_utc=np.array(utc_now()),
    )
    print(output_file)
    print(json.dumps({"valid_object_frames": int(object_valid_mask.sum()), "num_frames": num_frames}, ensure_ascii=False))


def cmd_export_package(args: argparse.Namespace) -> None:
    clip_dir = Path(args.clip_dir).resolve()
    fp_scene_dir = Path(args.foundationpose_scene_dir).resolve()
    hand_sequence_file = Path(args.hand_sequence_file).resolve()
    object_sequence_file = Path(args.object_sequence_file).resolve()
    output_dir = Path(args.output_dir).resolve()

    hand = np.load(hand_sequence_file, allow_pickle=True)
    obj = np.load(object_sequence_file, allow_pickle=True)
    frames = list_rgb_frames(clip_dir / "rgb")
    frame_ids = [idx for idx, _ in frames]
    first_img = read_rgb(frames[0][1])
    image_height, image_width = first_img.shape[:2]
    K = load_cam_k(clip_dir / "cam_K.txt")
    mesh_path = resolve_mesh_path(clip_dir / "cad.info")
    object_vertices = load_obj_vertices(mesh_path)
    object_name = object_name_from_mesh(mesh_path)

    cam_T_object = np.asarray(obj["cam_T_object"], dtype=np.float32)
    object_valid_mask = np.asarray(obj["object_valid_mask"], dtype=bool)
    object_pcd = np.zeros((len(frame_ids), object_vertices.shape[0], 3), dtype=np.float32)
    for i in range(len(frame_ids)):
        if not object_valid_mask[i]:
            continue
        R = cam_T_object[i, :3, :3]
        t = cam_T_object[i, :3, 3]
        object_pcd[i] = (object_vertices @ R.T + t[None, :]).astype(np.float32)

    depth_valid_mask = np.zeros((len(frame_ids),), dtype=bool)
    if (clip_dir / "depth_000000.png").exists() and len(depth_valid_mask) > 0:
        depth_valid_mask[0] = True

    manifest = {
        "source_line": "sora",
        "sequence_id": clip_dir.name,
        "source_dataset": "GeneratedVideo",
        "source_variant": "parsed_side",
        "sequence_name": clip_dir.name,
        "camera_serial": "generated_camera",
        "object_name": object_name,
        "object_id": -1,
        "object_mesh_path": str(mesh_path),
        "num_frames": len(frame_ids),
        "image_width": int(image_width),
        "image_height": int(image_height),
        "units": "meter",
        "coord_system": "camera",
        "rgb_dir": str((clip_dir / "rgb").resolve()),
        "depth_dir": str((fp_scene_dir / "depth").resolve()),
        "has_gt": False,
        "has_dense_depth": False,
        "camera_file": "camera.npz",
        "hand_file": "hand.npz",
        "object_file": "object.npz",
        "points_file": "points.npz",
        "source_clip_dir": str(clip_dir),
        "source_hand_sequence": str(hand_sequence_file),
        "source_object_sequence": str(object_sequence_file),
        "source_foundationpose_scene_dir": str(fp_scene_dir),
        "depth_bridge_mode": "repeat_first_frame_depth",
        "generated_at_utc": utc_now(),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    np.savez_compressed(
        output_dir / "camera.npz",
        K=K.reshape(1, 3, 3),
        frame_ids=np.asarray(frame_ids, dtype=np.int32),
        image_size=np.asarray([image_width, image_height], dtype=np.int32),
    )
    np.savez_compressed(
        output_dir / "hand.npz",
        cam_T_wrist=np.asarray(hand["cam_T_wrist"], dtype=np.float32),
        mano_pose=np.asarray(hand["mano_pose"], dtype=np.float32),
        mano_shape=np.asarray(hand["mano_shape"], dtype=np.float32),
        hand_joints_3d=np.asarray(hand["hand_joints_3d"], dtype=np.float32),
        hand_valid_mask=np.asarray(hand["hand_valid_mask"], dtype=bool),
        mano_side=np.asarray(hand["mano_side"]),
    )
    np.savez_compressed(
        output_dir / "object.npz",
        cam_T_object=cam_T_object,
        object_valid_mask=object_valid_mask,
        object_name=np.array(object_name),
        object_id=np.array(-1, dtype=np.int32),
    )
    np.savez_compressed(
        output_dir / "points.npz",
        hand_pcd=np.asarray(hand["hand_pcd"], dtype=np.float32),
        object_pcd=object_pcd,
        depth_valid_mask=depth_valid_mask,
    )
    print(output_dir)
    print(json.dumps({"valid_hand_frames": int(np.asarray(hand["hand_valid_mask"], dtype=bool).sum()), "valid_object_frames": int(object_valid_mask.sum())}, ensure_ascii=False))


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Generated-video smoke-test adapters for hand/object/package preparation")
    sub = ap.add_subparsers(dest="cmd", required=True)

    hand_scene = sub.add_parser("prepare_hand_scene")
    hand_scene.add_argument("--clip_dir", required=True)
    hand_scene.add_argument("--output_dir", required=True)
    hand_scene.add_argument("--hand_side", default="right", choices=("right", "left"))
    hand_scene.add_argument("--anchor_frames", type=parse_anchor_frames, default=list(DEFAULT_ANCHOR_FRAMES))
    hand_scene.add_argument("--bbox_expand", type=float, default=1.15)
    hand_scene.set_defaults(func=cmd_prepare_hand_scene)

    hand_export = sub.add_parser("export_hand_sequence")
    hand_export.add_argument("--scene_dir", required=True)
    hand_export.add_argument("--output_file", required=True)
    hand_export.set_defaults(func=cmd_export_hand_sequence)

    fp_scene = sub.add_parser("prepare_fp_scene")
    fp_scene.add_argument("--clip_dir", required=True)
    fp_scene.add_argument("--output_dir", required=True)
    fp_scene.set_defaults(func=cmd_prepare_fp_scene)

    obj_export = sub.add_parser("export_object_sequence")
    obj_export.add_argument("--scene_dir", required=True)
    obj_export.add_argument("--output_file", required=True)
    obj_export.set_defaults(func=cmd_export_object_sequence)

    pkg_export = sub.add_parser("export_package")
    pkg_export.add_argument("--clip_dir", required=True)
    pkg_export.add_argument("--foundationpose_scene_dir", required=True)
    pkg_export.add_argument("--hand_sequence_file", required=True)
    pkg_export.add_argument("--object_sequence_file", required=True)
    pkg_export.add_argument("--output_dir", required=True)
    pkg_export.set_defaults(func=cmd_export_package)
    return ap


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
