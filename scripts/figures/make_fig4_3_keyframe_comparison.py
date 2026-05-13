#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from piom.data.dexycb_training_dataset import DexYCBPIOMDataset, collate_piom_batch
from piom.geometry.reconstruction import reconstruct_hand_pcd, reconstruct_object_pcd_and_normals
from piom.models.piom_model import PIOMModel, PIOMModelConfig
from piom.training.train_piom import move_batch_to_device, resolve_device


DEFAULT_RUN_DIR = Path(
    "./_DATA/paper_repro/dexycb/derived/piom_training_runs/"
    "engineering_exploratory_piom_v1_modalityfix_s0_pt5s_ft320_lr1e5_temporalplusscale_20260411_r16"
)
DEFAULT_MANIFEST_ROOT = Path(
    "./_DATA/paper_repro/dexycb/derived/piom_training_data/manifests_modalityfix_s0train_20260407"
)
DEFAULT_OUTPUT_DIR = Path("./thesis_figures")
VISUAL_OBJECT_PRIORITY = {
    "035_power_drill": 2.0,
    "021_bleach_cleanser": 2.0,
    "006_mustard_bottle": 1.5,
    "002_master_chef_can": 1.5,
    "019_pitcher_base": 1.5,
    "008_pudding_box": 1.0,
    "052_extra_large_clamp": 1.0,
}


@dataclass
class Candidate:
    sequence_id: str
    object_name: str
    num_frames: int
    d_mpjpe: float
    d_adds: float
    d_fd_hand: float
    d_fd_obj: float
    base_mpjpe: float
    fin_mpjpe: float
    score: float


def load_eval_candidates(run_dir: Path) -> list[Candidate]:
    baseline = json.loads((run_dir / "eval_baseline.json").read_text(encoding="utf-8"))["items"]
    finetune = json.loads((run_dir / "eval_finetune.json").read_text(encoding="utf-8"))["items"]
    baseline_by_id = {row["sequence_id"]: row for row in baseline}
    candidates: list[Candidate] = []
    for row in finetune:
        seq_id = row["sequence_id"]
        base = baseline_by_id[seq_id]
        if int(row["num_frames"]) < 40:
            continue
        d_mpjpe = float(base["mpjpe_mm"] - row["mpjpe_mm"])
        d_adds = float(base["adds_mm"] - row["adds_mm"])
        d_fd_hand = float(base["fd_hand_mm"] - row["fd_hand_mm"])
        d_fd_obj = float(base["fd_object_mm"] - row["fd_object_mm"])
        bonus = VISUAL_OBJECT_PRIORITY.get(row["object_name"], 0.0)
        score = d_mpjpe + 0.01 * d_fd_hand + 0.01 * d_fd_obj + bonus
        candidates.append(
            Candidate(
                sequence_id=seq_id,
                object_name=row["object_name"],
                num_frames=int(row["num_frames"]),
                d_mpjpe=d_mpjpe,
                d_adds=d_adds,
                d_fd_hand=d_fd_hand,
                d_fd_obj=d_fd_obj,
                base_mpjpe=float(base["mpjpe_mm"]),
                fin_mpjpe=float(row["mpjpe_mm"]),
                score=score,
            )
        )
    candidates.sort(key=lambda x: x.score, reverse=True)
    return candidates


def pick_sequences(candidates: list[Candidate], requested: list[str] | None = None) -> list[Candidate]:
    if requested:
        wanted = set(requested)
        out = [c for c in candidates if c.sequence_id in wanted]
        if len(out) != len(wanted):
            missing = sorted(wanted - {c.sequence_id for c in out})
            raise RuntimeError(f"requested sequence_ids not found: {missing}")
        return out
    chosen: list[Candidate] = []
    used_objects: set[str] = set()
    for cand in candidates:
        if cand.object_name in used_objects:
            continue
        chosen.append(cand)
        used_objects.add(cand.object_name)
        if len(chosen) == 2:
            return chosen
    if len(chosen) < 2:
        raise RuntimeError("not enough valid candidates to choose 2 sequences")
    return chosen


def subsample_points(points: np.ndarray, n: int) -> np.ndarray:
    if len(points) <= n:
        return points
    idx = np.linspace(0, len(points) - 1, n).round().astype(int)
    return points[idx]


def min_hand_object_distance(hand_pcd: np.ndarray, object_pcd: np.ndarray) -> float:
    hand = subsample_points(hand_pcd, 160)
    obj = subsample_points(object_pcd, 320)
    diff = hand[:, None, :] - obj[None, :, :]
    return float(np.sqrt(np.sum(diff * diff, axis=-1)).min())


def select_keyframes(input_hand_pcd: np.ndarray, input_object_pcd: np.ndarray, valid_mask: np.ndarray) -> list[int]:
    valid_idx = np.where(valid_mask)[0]
    if len(valid_idx) < 4:
        return [int(x) for x in np.linspace(0, len(valid_mask) - 1, 4).round()]

    dists = []
    obj_z = []
    for idx in valid_idx:
        dists.append(min_hand_object_distance(input_hand_pcd[idx], input_object_pcd[idx]))
        obj_z.append(float(input_object_pcd[idx][:, 2].mean()))
    dists = np.asarray(dists)
    obj_z = np.asarray(obj_z)

    contact_pos = int(np.argmin(dists))
    contact_frame = int(valid_idx[contact_pos])
    approach_frame = int(valid_idx[max(0, contact_pos // 2)])
    post_contact_z = obj_z[contact_pos:]
    hold_frame = int(valid_idx[contact_pos + int(np.argmax(post_contact_z))]) if len(post_contact_z) else contact_frame
    end_frame = int(valid_idx[-1])

    frames = []
    for f in [approach_frame, contact_frame, hold_frame, end_frame]:
        if f not in frames:
            frames.append(f)
    if len(frames) < 4:
        fallback = [int(valid_idx[int(round(i))]) for i in np.linspace(0, len(valid_idx) - 1, 4)]
        for f in fallback:
            if f not in frames:
                frames.append(f)
            if len(frames) == 4:
                break
    frames = sorted(frames)[:4]
    return frames


def load_model(checkpoint: Path, device: torch.device) -> PIOMModel:
    payload = torch.load(checkpoint, map_location=device)
    state = payload["model_state_dict"] if isinstance(payload, dict) and "model_state_dict" in payload else payload
    model = PIOMModel(PIOMModelConfig()).to(device)
    model.load_state_dict(state)
    model.eval()
    return model


def build_sequence_payload(dataset: DexYCBPIOMDataset, sequence_id: str, model: PIOMModel, device: torch.device) -> dict[str, object]:
    index = next(i for i, row in enumerate(dataset.rows) if row["sequence_id"] == sequence_id)
    sample = dataset[index]
    batch = collate_piom_batch([sample])
    batch = move_batch_to_device(batch, device)
    with torch.no_grad():
        pred = model(batch)
    pred_hand = reconstruct_hand_pcd(pred["cam_T_wrist"], pred["mano_pose"], batch["target_mano_shape"])
    pred_obj, _ = reconstruct_object_pcd_and_normals(pred["cam_T_object"], batch["object_mesh_path"])

    return {
        "sequence_id": sequence_id,
        "object_name": sample["object_name"],
        "frame_ids": batch["frame_ids"][0].detach().cpu().numpy(),
        "input_hand_pcd": batch["input_hand_pcd"][0].detach().cpu().numpy(),
        "input_object_pcd": batch["input_object_pcd"][0].detach().cpu().numpy(),
        "input_valid_mask": (batch["input_hand_valid_mask"][0] & batch["input_object_valid_mask"][0]).detach().cpu().numpy().astype(bool),
        "target_hand_pcd": batch["target_hand_pcd"][0].detach().cpu().numpy(),
        "target_object_pcd": batch["target_object_pcd"][0].detach().cpu().numpy(),
        "target_valid_mask": (batch["target_hand_valid_mask"][0] & batch["target_object_valid_mask"][0]).detach().cpu().numpy().astype(bool),
        "pred_hand_pcd": pred_hand[0].detach().cpu().numpy(),
        "pred_object_pcd": pred_obj[0].detach().cpu().numpy(),
    }


def compute_sequence_bounds(seq_payload: dict[str, object], frames: list[int]) -> tuple[np.ndarray, np.ndarray]:
    pts = []
    for key in ["input_hand_pcd", "input_object_pcd", "pred_hand_pcd", "pred_object_pcd", "target_hand_pcd", "target_object_pcd"]:
        arr = seq_payload[key]
        for f in frames:
            pts.append(arr[f])
    all_pts = np.concatenate(pts, axis=0)
    mn = all_pts.min(axis=0)
    mx = all_pts.max(axis=0)
    center = (mn + mx) / 2.0
    radius = float(np.max(mx - mn) / 2.0)
    radius *= 1.15
    return center - radius, center + radius


def draw_frame(ax, hand_pts: np.ndarray, obj_pts: np.ndarray, bounds_min: np.ndarray, bounds_max: np.ndarray) -> None:
    hand = subsample_points(hand_pts, 320)
    obj = subsample_points(obj_pts, 480)
    ax.scatter(obj[:, 0], obj[:, 1], obj[:, 2], s=5, c="#4C78A8", alpha=0.95, linewidths=0)
    ax.scatter(hand[:, 0], hand[:, 1], hand[:, 2], s=5, c="#F58518", alpha=0.95, linewidths=0)
    ax.set_xlim(bounds_min[0], bounds_max[0])
    ax.set_ylim(bounds_min[1], bounds_max[1])
    ax.set_zlim(bounds_min[2], bounds_max[2])
    ax.view_init(elev=18, azim=-58)
    ax.set_facecolor("white")
    ax.grid(False)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    ax.set_box_aspect((1, 1, 1))
    for axis in [ax.xaxis, ax.yaxis, ax.zaxis]:
        try:
            axis.pane.fill = False
            axis.pane.set_edgecolor("white")
        except Exception:
            pass


def render_figure(sequences: list[dict[str, object]], candidates: list[Candidate], output_png: Path, output_note: Path) -> None:
    seq_meta = {c.sequence_id: c for c in candidates}
    fig = plt.figure(figsize=(18, 20), dpi=200)
    gs = fig.add_gridspec(6, 4, wspace=0.02, hspace=0.10)

    note_lines = ["# Figure 4-3 keyframe comparison", ""]

    for seq_block, seq in enumerate(sequences):
        frames = select_keyframes(seq["input_hand_pcd"], seq["input_object_pcd"], seq["input_valid_mask"])
        bounds_min, bounds_max = compute_sequence_bounds(seq, frames)
        meta = seq_meta[seq["sequence_id"]]
        seq_title = f"Sequence {seq_block + 1}: {seq['object_name']} | {seq['sequence_id']}"

        title_ax = fig.add_subplot(gs[seq_block * 3, :], frame_on=False)
        title_ax.set_axis_off()
        title_ax.text(0.0, 1.08, seq_title, fontsize=13, fontweight="bold", ha="left", va="bottom", transform=title_ax.transAxes)

        row_specs = [
            ("Parsed", "input_hand_pcd", "input_object_pcd"),
            ("Optimized", "pred_hand_pcd", "pred_object_pcd"),
            ("Reference", "target_hand_pcd", "target_object_pcd"),
        ]

        for r, (row_label, hand_key, obj_key) in enumerate(row_specs):
            for c, frame_idx in enumerate(frames):
                ax = fig.add_subplot(gs[seq_block * 3 + r, c], projection="3d")
                draw_frame(ax, seq[hand_key][frame_idx], seq[obj_key][frame_idx], bounds_min, bounds_max)
                if r == 0:
                    ax.set_title(f"Frame {int(seq['frame_ids'][frame_idx])}", fontsize=10, pad=8)
                if c == 0:
                    ax.text2D(-0.12, 0.5, row_label, transform=ax.transAxes, rotation=90, va="center", ha="center", fontsize=11)

        note_lines.extend(
            [
                f"## {seq_title}",
                f"- selected sequence: `{seq['sequence_id']}`",
                f"- object: `{seq['object_name']}`",
                f"- selection reason: visually distinctive object with large measured improvement; MPJPE `{meta.base_mpjpe:.2f} -> {meta.fin_mpjpe:.2f}`, hand FD improvement `{meta.d_fd_hand:.2f} mm`, object FD improvement `{meta.d_fd_obj:.2f} mm`.",
                f"- key frames: {', '.join(str(int(seq['frame_ids'][f])) for f in frames)}",
                "- phase mapping: approach / contact / hold-or-lift / end (automatically approximated from hand-object proximity and object height trajectory).",
                "- visual cue to mention: compare Parsed against Optimized for reduced hand jitter and more stable hand-object relative pose; Reference is shown for context.",
                "",
            ]
        )

    fig.patch.set_facecolor("white")
    fig.savefig(output_png, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    output_note.write_text("\n".join(note_lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate thesis Figure 4-3 keyframe comparison from PIOM outputs")
    ap.add_argument("--run_dir", default=str(DEFAULT_RUN_DIR))
    ap.add_argument("--manifest_root", default=str(DEFAULT_MANIFEST_ROOT))
    ap.add_argument("--checkpoint", default="")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--output_dir", default=str(DEFAULT_OUTPUT_DIR))
    ap.add_argument("--sequence_id", action="append", default=[])
    args = ap.parse_args()

    run_dir = Path(args.run_dir).resolve()
    manifest_root = Path(args.manifest_root).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = Path(args.checkpoint).resolve() if args.checkpoint else run_dir / "finetune_last.pt"
    output_png = output_dir / "fig4_3_keyframe_comparison.png"
    output_note = output_dir / "fig4_3_keyframe_comparison.md"

    candidates = load_eval_candidates(run_dir)
    chosen = pick_sequences(candidates, requested=args.sequence_id or None)

    device = resolve_device(args.device)
    model = load_model(checkpoint, device)
    dataset = DexYCBPIOMDataset(stage="finetune", split_name="s0_test", manifest_root=manifest_root)
    sequences = [build_sequence_payload(dataset, cand.sequence_id, model, device) for cand in chosen]

    render_figure(sequences, candidates, output_png, output_note)
    print(output_png)
    print(output_note)
    print("selected_sequences=" + json.dumps([c.sequence_id for c in chosen], ensure_ascii=False))


if __name__ == "__main__":
    main()
