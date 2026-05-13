#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection

HAND_BONES = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
]

OBJECT_PATCH_N = 900
OBJECT_POINT_SIZE = 0.9
OBJECT_ALPHA = 0.28
JOINT_POINT_SIZE = 7.5
BONE_LINE_WIDTH = 1.2
FIGSIZE = (10.6, 5.15)
FIG_DPI = 260
CROP_PAD = 1.02
MIN_AXIS_RATIO = 0.28
VIEW_ELEV = 18
VIEW_AZIM = -58
OBJECT_FACE_ALPHA = 0.16
OBJECT_EDGE_ALPHA = 0.45
OBJECT_EDGE_WIDTH = 0.35


def subsample(points: np.ndarray, n: int) -> np.ndarray:
    if len(points) <= n:
        return points
    idx = np.linspace(0, len(points) - 1, n).round().astype(int)
    return points[idx]


def min_hand_object_distance(hand_pcd: np.ndarray, object_pcd: np.ndarray) -> float:
    hand = subsample(hand_pcd, 192)
    obj = subsample(object_pcd, 384)
    diff = hand[:, None, :] - obj[None, :, :]
    return float(np.sqrt(np.sum(diff * diff, axis=-1)).min())


def select_keyframes(payload: dict[str, np.ndarray]) -> list[int]:
    valid = np.asarray(payload["input_hand_valid_mask"], dtype=bool) & np.asarray(payload["input_object_valid_mask"], dtype=bool)
    valid_idx = np.where(valid)[0]
    if len(valid_idx) == 0:
        total = len(payload["frame_ids"])
        return sorted(set(int(round(x)) for x in np.linspace(0, total - 1, 4)))
    start = int(valid_idx[0])
    end = int(valid_idx[-1])
    dists = np.asarray([min_hand_object_distance(payload["input_hand_pcd"][i], payload["input_object_pcd"][i]) for i in valid_idx], dtype=np.float32)
    contact = int(valid_idx[int(np.argmin(dists))])
    pre_contact = int(valid_idx[max(0, len(valid_idx) // 3)])
    frames = [start, pre_contact, contact, end]
    dedup = []
    for frame in frames:
        if frame not in dedup:
            dedup.append(frame)
    while len(dedup) < 4:
        extra = int(valid_idx[int(round((len(valid_idx) - 1) * len(dedup) / 3.0))])
        if extra not in dedup:
            dedup.append(extra)
        else:
            break
    return sorted(dedup[:4])


def resolve_frame_indices(payload: dict[str, np.ndarray], requested_frame_ids: list[int]) -> list[int]:
    frame_ids = np.asarray(payload["frame_ids"], dtype=np.int32)
    frame_to_index = {int(frame_id): idx for idx, frame_id in enumerate(frame_ids.tolist())}
    missing = [frame_id for frame_id in requested_frame_ids if frame_id not in frame_to_index]
    if missing:
        raise RuntimeError(f"requested frame_ids missing from prediction file: {missing}")
    return [int(frame_to_index[frame_id]) for frame_id in requested_frame_ids]


def focus_object_patch(object_pcd: np.ndarray, joints: np.ndarray, n: int = OBJECT_PATCH_N) -> np.ndarray:
    if len(object_pcd) <= n:
        return object_pcd
    hand_center = joints.mean(axis=0, keepdims=True)
    dist = np.linalg.norm(object_pcd - hand_center, axis=1)
    keep = np.argpartition(dist, n - 1)[:n]
    return object_pcd[keep]


def parse_obj_mesh(mesh_path: Path) -> tuple[np.ndarray, np.ndarray]:
    vertices: list[list[float]] = []
    faces: list[list[int]] = []
    with mesh_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("v "):
                parts = line.strip().split()
                if len(parts) >= 4:
                    vertices.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif line.startswith("f "):
                parts = line.strip().split()[1:]
                idxs: list[int] = []
                for part in parts:
                    token = part.split("/")[0]
                    if not token:
                        continue
                    idx = int(token)
                    if idx < 0:
                        idx = len(vertices) + idx
                    else:
                        idx = idx - 1
                    idxs.append(idx)
                if len(idxs) < 3:
                    continue
                for i in range(1, len(idxs) - 1):
                    faces.append([idxs[0], idxs[i], idxs[i + 1]])
    if not vertices or not faces:
        raise RuntimeError(f"failed to parse OBJ mesh from {mesh_path}")
    return np.asarray(vertices, dtype=np.float32), np.asarray(faces, dtype=np.int32)


def resolve_local_mesh_path(mesh_path_str: str, parsed_sequence: Path | None) -> Path | None:
    raw = Path(mesh_path_str)
    candidates = []
    if raw.exists():
        candidates.append(raw)
    if parsed_sequence is not None:
        run_root = parsed_sequence.parent.parent
        parts = raw.parts
        if "source_clip" in parts:
            idx = parts.index("source_clip")
            rel = Path(*parts[idx:])
            candidates.append(run_root / "source_clip" / Path(*parts[idx + 1:]))
            candidates.append(run_root / "remote_artifacts" / rel)
        candidates.append(run_root / raw.name)
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    return None


def transform_points(points: np.ndarray, cam_T_object: np.ndarray) -> np.ndarray:
    rot = cam_T_object[:3, :3]
    trans = cam_T_object[:3, 3]
    return (points @ rot.T) + trans[None, :]


def build_mesh_payload(parsed_sequence: Path | None) -> dict[str, np.ndarray] | None:
    if parsed_sequence is None or not parsed_sequence.exists():
        return None
    parsed = np.load(parsed_sequence, allow_pickle=True)
    if "object_mesh_path" not in parsed.files:
        return None
    mesh_path = resolve_local_mesh_path(str(np.asarray(parsed["object_mesh_path"]).item()), parsed_sequence)
    if mesh_path is None:
        return None
    verts, faces = parse_obj_mesh(mesh_path)
    return {
        "vertices": verts,
        "faces": faces,
        "mesh_path": np.array(str(mesh_path)),
    }


def compute_bounds(payload: dict[str, np.ndarray], frames: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return compute_bounds_for_frames(payload, frames)


def compute_bounds_for_frames(payload: dict[str, np.ndarray], frames: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    hand_pts = []
    object_pts = []
    input_hand = np.asarray(payload["input_hand_joints_3d"], dtype=np.float32)
    pred_hand = np.asarray(payload["pred_hand_joints"], dtype=np.float32)
    input_object = np.asarray(payload["input_object_pcd"], dtype=np.float32)
    pred_object = np.asarray(payload["pred_object_pcd"], dtype=np.float32)
    for frame in frames:
        hand_pts.append(input_hand[frame])
        hand_pts.append(pred_hand[frame])
        object_pts.append(focus_object_patch(input_object[frame], input_hand[frame]))
        object_pts.append(focus_object_patch(pred_object[frame], pred_hand[frame]))
    all_hand = np.concatenate(hand_pts, axis=0)
    all_object = np.concatenate(object_pts, axis=0)
    hand_mn = all_hand.min(axis=0)
    hand_mx = all_hand.max(axis=0)
    object_mn = np.quantile(all_object, 0.01, axis=0)
    object_mx = np.quantile(all_object, 0.99, axis=0)
    mn = np.minimum(hand_mn, object_mn)
    mx = np.maximum(hand_mx, object_mx)
    center = (mn + mx) / 2.0
    span = mx - mn
    max_span = float(np.max(span))
    min_span = max(max_span * MIN_AXIS_RATIO, 0.015)
    span = np.maximum(span, min_span)
    half = span * 0.5 * CROP_PAD
    bounds_min = center - half
    bounds_max = center + half
    return bounds_min, bounds_max, bounds_max - bounds_min


def style_axes(ax, box_span: np.ndarray) -> None:
    ax.set_facecolor("white")
    ax.grid(False)
    ax.set_box_aspect(box_span)
    ax.set_proj_type("ortho")
    if hasattr(ax, "dist"):
        ax.dist = 6.2
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_ticks([])
        axis.line.set_color((1.0, 1.0, 1.0, 0.0))
        axis.pane.fill = False
        axis.pane.set_edgecolor((1.0, 1.0, 1.0, 0.0))
    ax.set_axis_off()


def draw_hand_skeleton(ax, joints: np.ndarray) -> None:
    for a, b in HAND_BONES:
        ax.plot(
            [joints[a, 0], joints[b, 0]],
            [joints[a, 1], joints[b, 1]],
            [joints[a, 2], joints[b, 2]],
            color="#F58518",
            alpha=0.96,
            linewidth=BONE_LINE_WIDTH,
        )
    ax.scatter(
        joints[:, 0],
        joints[:, 1],
        joints[:, 2],
        s=JOINT_POINT_SIZE,
        c="#F58518",
        alpha=0.98,
        linewidths=0,
        depthshade=False,
    )


def draw_object_mesh(ax, vertices: np.ndarray, faces: np.ndarray, cam_T_object: np.ndarray) -> None:
    verts_cam = transform_points(vertices, cam_T_object)
    tris = verts_cam[faces]
    poly = Poly3DCollection(
        tris,
        facecolors=(76 / 255.0, 120 / 255.0, 168 / 255.0, OBJECT_FACE_ALPHA),
        edgecolors=(76 / 255.0, 120 / 255.0, 168 / 255.0, OBJECT_EDGE_ALPHA),
        linewidths=OBJECT_EDGE_WIDTH,
    )
    poly.set_zsort("average")
    ax.add_collection3d(poly)


def draw_frame(
    ax,
    hand_joints: np.ndarray,
    object_pcd: np.ndarray,
    object_pose: np.ndarray,
    mesh_payload: dict[str, np.ndarray] | None,
    bounds_min: np.ndarray,
    bounds_max: np.ndarray,
    box_span: np.ndarray,
) -> None:
    if mesh_payload is not None:
        draw_object_mesh(
            ax,
            np.asarray(mesh_payload["vertices"], dtype=np.float32),
            np.asarray(mesh_payload["faces"], dtype=np.int32),
            np.asarray(object_pose, dtype=np.float32),
        )
    else:
        obj = focus_object_patch(np.asarray(object_pcd, dtype=np.float32), np.asarray(hand_joints, dtype=np.float32))
        obj = subsample(obj, OBJECT_PATCH_N)
        ax.scatter(
            obj[:, 0],
            obj[:, 1],
            obj[:, 2],
            s=OBJECT_POINT_SIZE,
            c="#4C78A8",
            alpha=OBJECT_ALPHA,
            linewidths=0,
            depthshade=False,
        )
    draw_hand_skeleton(ax, np.asarray(hand_joints, dtype=np.float32))
    ax.set_xlim(bounds_min[0], bounds_max[0])
    ax.set_ylim(bounds_min[1], bounds_max[1])
    ax.set_zlim(bounds_min[2], bounds_max[2])
    ax.view_init(elev=VIEW_ELEV, azim=VIEW_AZIM)
    style_axes(ax, box_span)


def render_figure(
    prediction_npz: Path,
    output_png: Path,
    requested_frame_ids: list[int] | None = None,
    *,
    per_frame_bounds: bool = False,
    parsed_sequence: Path | None = None,
) -> dict[str, object]:
    pred = np.load(prediction_npz, allow_pickle=True)
    payload = {k: pred[k] for k in pred.files}
    mesh_payload = build_mesh_payload(parsed_sequence)
    frames = select_keyframes(payload) if not requested_frame_ids else resolve_frame_indices(payload, requested_frame_ids)
    bounds_by_frame: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    if per_frame_bounds:
        for frame_idx in frames:
            bounds_by_frame[frame_idx] = compute_bounds_for_frames(payload, [frame_idx])
    else:
        shared = compute_bounds(payload, frames)
        for frame_idx in frames:
            bounds_by_frame[frame_idx] = shared

    fig = plt.figure(figsize=FIGSIZE, dpi=FIG_DPI)
    gs = fig.add_gridspec(2, 4, wspace=0.02, hspace=0.025)
    row_specs = [
        ("Parsed", "input_hand_joints_3d", "input_object_pcd", "input_cam_T_object"),
        ("Optimized", "pred_hand_joints", "pred_object_pcd", "pred_cam_T_object"),
    ]
    frame_ids = np.asarray(payload["frame_ids"], dtype=np.int32)
    for r, (row_name, hand_key, obj_key, pose_key) in enumerate(row_specs):
        for c, frame_idx in enumerate(frames):
            ax = fig.add_subplot(gs[r, c], projection="3d")
            draw_frame(
                ax,
                np.asarray(payload[hand_key], dtype=np.float32)[frame_idx],
                np.asarray(payload[obj_key], dtype=np.float32)[frame_idx],
                np.asarray(payload[pose_key], dtype=np.float32)[frame_idx],
                mesh_payload,
                bounds_by_frame[frame_idx][0],
                bounds_by_frame[frame_idx][1],
                bounds_by_frame[frame_idx][2],
            )
            if r == 0:
                ax.set_title(f"Frame {int(frame_ids[frame_idx])}", fontsize=8, pad=1.5)
            if c == 0:
                ax.text2D(-0.08, 0.5, row_name, transform=ax.transAxes, rotation=90, va="center", ha="center", fontsize=9, fontweight="bold")

    sequence_id = str(np.asarray(payload["sequence_id"]).item())
    object_name = str(np.asarray(payload["object_name"]).item())
    fig.suptitle(f"{sequence_id} | {object_name}", fontsize=10, y=0.982)
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    summary = {
        "sequence_id": sequence_id,
        "object_name": object_name,
        "selected_frames": [int(frame_ids[f]) for f in frames],
        "per_frame_bounds": bool(per_frame_bounds),
        "uses_mesh": bool(mesh_payload is not None),
        "output_png": str(output_png),
    }
    note_path = output_png.with_suffix(".json")
    note_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Render a before/after keyframe comparison for one generated-video PIOM smoke test")
    ap.add_argument("--prediction_npz", required=True)
    ap.add_argument("--output_png", required=True)
    ap.add_argument("--frame_ids", nargs="*", type=int, help="Optional explicit frame ids to render, e.g. --frame_ids 64 65 66 67")
    ap.add_argument("--per_frame_bounds", action="store_true", help="Use a separate tight crop for each column; Parsed/Optimized in the same column share bounds")
    ap.add_argument("--parsed_sequence", help="Optional parsed sequence npz used to recover object_mesh_path for mesh rendering")
    args = ap.parse_args()
    render_figure(
        Path(args.prediction_npz).resolve(),
        Path(args.output_png).resolve(),
        requested_frame_ids=args.frame_ids,
        per_frame_bounds=args.per_frame_bounds,
        parsed_sequence=Path(args.parsed_sequence).resolve() if args.parsed_sequence else None,
    )


if __name__ == "__main__":
    main()
