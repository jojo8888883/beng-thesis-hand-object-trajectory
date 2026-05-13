#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


FIGSIZE = (13.6, 4.6)
FIG_DPI = 260
BAR_COLOR = "#4C78A8"
HIST_COLOR = "#72B7B2"
MEAN_COLOR = "#E45756"
MEDIAN_COLOR = "#F58518"


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main() -> None:
    ap = argparse.ArgumentParser(description="Build generated-video proxy overview figure")
    ap.add_argument("--per_sequence_csv", required=True)
    ap.add_argument("--per_object_csv", required=True)
    ap.add_argument("--output_png", required=True)
    ap.add_argument("--output_json", required=True)
    args = ap.parse_args()

    per_seq = read_rows(Path(args.per_sequence_csv).resolve())
    per_obj = read_rows(Path(args.per_object_csv).resolve())

    reductions = [float(row["hand_object_min_distance_mm_reduction"]) for row in per_seq]
    valid_frame_ratio = [float(row["valid_frame_ratio"]) for row in per_seq]
    improved_count = sum(x > 0 for x in reductions)

    obj_names = [row["object_name"] for row in per_obj]
    obj_success = [int(row["successful_count"]) for row in per_obj]
    obj_requested = [int(row["requested_count"]) for row in per_obj]
    obj_valid = [float(row["valid_frame_ratio_mean"]) for row in per_obj]
    obj_reduction = [float(row["hand_object_min_distance_mm_reduction_mean"]) for row in per_obj]

    fig, axes = plt.subplots(1, 3, figsize=FIGSIZE, dpi=FIG_DPI)

    ax = axes[0]
    bins = 26
    ax.hist(reductions, bins=bins, color=HIST_COLOR, edgecolor="white", linewidth=0.6)
    mean_v = sum(reductions) / len(reductions)
    median_v = sorted(reductions)[len(reductions) // 2]
    ax.axvline(mean_v, color=MEAN_COLOR, linewidth=1.6, linestyle="-", label=f"Mean {mean_v:.2f} mm")
    ax.axvline(median_v, color=MEDIAN_COLOR, linewidth=1.4, linestyle="--", label=f"Median {median_v:.2f} mm")
    ax.set_title("(a) Min-Distance Change Distribution", fontsize=10)
    ax.set_xlabel("Before-After Min Distance Reduction (mm)", fontsize=9)
    ax.set_ylabel("Clip Count", fontsize=9)
    ax.grid(axis="y", alpha=0.2)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.text(
        0.03,
        0.95,
        f"Improved: {improved_count}/{len(reductions)}\nValid==1.0: {sum(v >= 0.999999 for v in valid_frame_ratio)}/{len(valid_frame_ratio)}",
        transform=ax.transAxes,
        fontsize=8,
        va="top",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#CCCCCC", alpha=0.9),
    )

    ax = axes[1]
    x = range(len(obj_names))
    bars = ax.bar(x, obj_valid, color=BAR_COLOR, alpha=0.9)
    ax.set_title("(b) Mean Valid Frame Ratio by Object", fontsize=10)
    ax.set_ylabel("Mean Valid Frame Ratio", fontsize=9)
    ax.set_ylim(0.0, 1.08)
    ax.set_xticks(list(x))
    ax.set_xticklabels(obj_names, rotation=24, ha="right", fontsize=8)
    ax.grid(axis="y", alpha=0.2)
    for idx, bar in enumerate(bars):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.025,
            f"{obj_valid[idx]:.3f}\n{obj_success[idx]}/{obj_requested[idx]}",
            ha="center",
            va="bottom",
            fontsize=7,
        )

    ax = axes[2]
    bars = ax.bar(x, obj_reduction, color=BAR_COLOR, alpha=0.9)
    ax.set_title("(c) Mean Min-Distance Reduction by Object", fontsize=10)
    ax.set_ylabel("Mean Reduction (mm)", fontsize=9)
    ax.set_xticks(list(x))
    ax.set_xticklabels(obj_names, rotation=24, ha="right", fontsize=8)
    ax.grid(axis="y", alpha=0.2)
    y_top = max(obj_reduction) if obj_reduction else 1.0
    ax.set_ylim(0.0, y_top * 1.28)
    for idx, bar in enumerate(bars):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + y_top * 0.04,
            f"{obj_reduction[idx]:.2f}",
            ha="center",
            va="bottom",
            fontsize=7,
        )

    fig.suptitle("Generated-Video Supplementary Line: Proxy Overview on 245 Successful Clips", fontsize=12, y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.95])

    output_png = Path(args.output_png).resolve()
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    summary = {
        "per_sequence_csv": str(Path(args.per_sequence_csv).resolve()),
        "per_object_csv": str(Path(args.per_object_csv).resolve()),
        "output_png": str(output_png),
        "clip_count": len(reductions),
        "improved_count": improved_count,
        "mean_reduction_mm": mean_v,
        "median_reduction_mm": median_v,
    }
    Path(args.output_json).resolve().write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
