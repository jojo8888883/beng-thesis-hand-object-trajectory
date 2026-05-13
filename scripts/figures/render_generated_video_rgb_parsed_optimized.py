#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from matplotlib.backends.backend_agg import FigureCanvasAgg


FIGSIZE = (10.6, 7.2)
FIG_DPI = 260
RGB_CROP_PAD = 1.30
RGB_MIN_CROP_SIZE = 96
ROW_LABEL_X = -0.08
WHITE_THRESH = 250


def load_before_after_module():
    module_path = Path(__file__).resolve().parent / "render_generated_video_before_after.py"
    spec = importlib.util.spec_from_file_location("generated_before_after", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


BEFORE_AFTER = load_before_after_module()


def project_points(points_cam: np.ndarray, K: np.ndarray) -> np.ndarray:
    pts = np.asarray(points_cam, dtype=np.float32)
    valid = pts[:, 2] > 1e-6
    pts = pts[valid]
    if len(pts) == 0:
        return np.zeros((0, 2), dtype=np.float32)
    fx = float(K[0, 0])
    fy = float(K[1, 1])
    cx = float(K[0, 2])
    cy = float(K[1, 2])
    x = fx * (pts[:, 0] / pts[:, 2]) + cx
    y = fy * (pts[:, 1] / pts[:, 2]) + cy
    return np.stack([x, y], axis=1)


def compute_rgb_crop_box(
    image_size: tuple[int, int],
    K: np.ndarray,
    hand_joints: np.ndarray,
    object_pcd: np.ndarray,
) -> tuple[int, int, int, int]:
    width, height = image_size
    hand_uv = project_points(hand_joints, K)
    object_uv = project_points(object_pcd, K)
    uv = np.concatenate([hand_uv, object_uv], axis=0) if len(object_uv) else hand_uv
    if len(uv) == 0:
        return (0, 0, width, height)
    mn = uv.min(axis=0)
    mx = uv.max(axis=0)
    center = (mn + mx) / 2.0
    size = np.maximum(mx - mn, RGB_MIN_CROP_SIZE)
    size = size * RGB_CROP_PAD
    half = size / 2.0
    x0 = int(np.floor(center[0] - half[0]))
    y0 = int(np.floor(center[1] - half[1]))
    x1 = int(np.ceil(center[0] + half[0]))
    y1 = int(np.ceil(center[1] + half[1]))
    x0 = max(0, x0)
    y0 = max(0, y0)
    x1 = min(width, x1)
    y1 = min(height, y1)
    if x1 <= x0 or y1 <= y0:
        return (0, 0, width, height)
    return (x0, y0, x1, y1)


def content_center_flip_180(image: np.ndarray) -> np.ndarray:
    mask = np.any(image < WHITE_THRESH, axis=2)
    ys, xs = np.where(mask)
    if len(xs) == 0 or len(ys) == 0:
        return image
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    out = image.copy()
    crop = out[y0 : y1 + 1, x0 : x1 + 1].copy()
    out[y0 : y1 + 1, x0 : x1 + 1] = np.rot90(crop, 2)
    return out


def render_rgb_parsed_optimized(
    prediction_npz: Path,
    parsed_sequence: Path,
    rgb_dir: Path,
    output_png: Path,
    requested_frame_ids: list[int] | None = None,
    *,
    rotate_pose_panels_180: bool = False,
) -> dict[str, object]:
    pred = np.load(prediction_npz, allow_pickle=True)
    payload = {k: pred[k] for k in pred.files}
    parsed = np.load(parsed_sequence, allow_pickle=True)
    parsed_payload = {k: parsed[k] for k in parsed.files}
    mesh_payload = BEFORE_AFTER.build_mesh_payload(parsed_sequence)
    frames = BEFORE_AFTER.select_keyframes(payload) if not requested_frame_ids else BEFORE_AFTER.resolve_frame_indices(payload, requested_frame_ids)
    bounds_by_frame = {
        frame_idx: BEFORE_AFTER.compute_bounds_for_frames(payload, [frame_idx])
        for frame_idx in frames
    }
    frame_ids = np.asarray(payload["frame_ids"], dtype=np.int32)
    K_source = payload["K"] if "K" in payload else parsed_payload["K"]
    K_all = np.asarray(K_source, dtype=np.float32)
    K = K_all[0] if K_all.ndim == 3 else K_all

    fig = plt.figure(figsize=FIGSIZE, dpi=FIG_DPI)
    gs = fig.add_gridspec(3, len(frames), wspace=0.02, hspace=0.02, height_ratios=[1.08, 1.0, 1.0])

    for c, frame_idx in enumerate(frames):
        frame_id = int(frame_ids[frame_idx])
        rgb_path = rgb_dir / f"frame_{frame_id:06d}.png"
        rgb = Image.open(rgb_path).convert("RGB")
        crop_box = compute_rgb_crop_box(
            rgb.size,
            K,
            np.asarray(payload["input_hand_joints_3d"], dtype=np.float32)[frame_idx],
            np.asarray(payload["input_object_pcd"], dtype=np.float32)[frame_idx],
        )
        crop = np.asarray(rgb.crop(crop_box))
        ax = fig.add_subplot(gs[0, c])
        ax.imshow(crop)
        ax.set_axis_off()
        ax.set_title(f"Frame {frame_id}", fontsize=8, pad=1.5)
        if c == 0:
            ax.text(ROW_LABEL_X, 0.5, "Generated RGB", transform=ax.transAxes, rotation=90, va="center", ha="center", fontsize=9, fontweight="bold")

    row_specs = [
        ("Parsed", "input_hand_joints_3d", "input_object_pcd", "input_cam_T_object"),
        ("Optimized", "pred_hand_joints", "pred_object_pcd", "pred_cam_T_object"),
    ]

    def render_pose_panel_image(
        hand_joints: np.ndarray,
        object_pcd: np.ndarray,
        object_pose: np.ndarray,
        bounds_min: np.ndarray,
        bounds_max: np.ndarray,
        box_span: np.ndarray,
    ) -> np.ndarray:
        panel_fig = plt.figure(figsize=(2.22, 2.10), dpi=FIG_DPI)
        FigureCanvasAgg(panel_fig)
        ax3d = panel_fig.add_subplot(111, projection="3d")
        BEFORE_AFTER.draw_frame(
            ax3d,
            hand_joints,
            object_pcd,
            object_pose,
            mesh_payload,
            bounds_min,
            bounds_max,
            box_span,
        )
        panel_fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
        panel_fig.canvas.draw()
        image = np.asarray(panel_fig.canvas.buffer_rgba())[..., :3].copy()
        plt.close(panel_fig)
        if rotate_pose_panels_180:
            image = content_center_flip_180(image)
        return image

    for r, (row_name, hand_key, obj_key, pose_key) in enumerate(row_specs, start=1):
        for c, frame_idx in enumerate(frames):
            panel_img = render_pose_panel_image(
                np.asarray(payload[hand_key], dtype=np.float32)[frame_idx],
                np.asarray(payload[obj_key], dtype=np.float32)[frame_idx],
                np.asarray(payload[pose_key], dtype=np.float32)[frame_idx],
                bounds_by_frame[frame_idx][0],
                bounds_by_frame[frame_idx][1],
                bounds_by_frame[frame_idx][2],
            )
            ax = fig.add_subplot(gs[r, c])
            ax.imshow(panel_img)
            ax.set_axis_off()
            if c == 0:
                ax.text(ROW_LABEL_X, 0.5, row_name, transform=ax.transAxes, rotation=90, va="center", ha="center", fontsize=9, fontweight="bold")

    sequence_id = str(np.asarray(payload["sequence_id"]).item())
    object_name = str(np.asarray(payload["object_name"]).item())
    fig.suptitle(f"{sequence_id} | {object_name}", fontsize=10, y=0.986)
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, dpi=300, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "sequence_id": sequence_id,
        "object_name": object_name,
        "selected_frames": [int(frame_ids[f]) for f in frames],
        "rgb_dir": str(rgb_dir),
        "parsed_sequence": str(parsed_sequence),
        "rotate_pose_panels_180": bool(rotate_pose_panels_180),
        "output_png": str(output_png),
    }
    output_png.with_suffix(".json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Render Generated RGB / Parsed / Optimized comparison for one generated-video sequence")
    ap.add_argument("--prediction_npz", required=True)
    ap.add_argument("--parsed_sequence", required=True)
    ap.add_argument("--rgb_dir", required=True)
    ap.add_argument("--output_png", required=True)
    ap.add_argument("--frame_ids", nargs="*", type=int, help="Optional explicit frame ids to render")
    ap.add_argument("--rotate_pose_panels_180", action="store_true", help="Apply a content-centered 180-degree flip to Parsed/Optimized rendered panels")
    args = ap.parse_args()
    render_rgb_parsed_optimized(
        Path(args.prediction_npz).resolve(),
        Path(args.parsed_sequence).resolve(),
        Path(args.rgb_dir).resolve(),
        Path(args.output_png).resolve(),
        requested_frame_ids=args.frame_ids,
        rotate_pose_panels_180=args.rotate_pose_panels_180,
    )


if __name__ == "__main__":
    main()
