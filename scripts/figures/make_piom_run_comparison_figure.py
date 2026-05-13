#!/usr/bin/env python3
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


DEFAULT_OUTPUT_DIR = Path("./thesis_figures")


@dataclass(frozen=True)
class MetricBlock:
    baseline: float
    finetune: float

    @property
    def delta(self) -> float:
        return self.finetune - self.baseline


RUNS: list[tuple[str, str, dict[str, MetricBlock]]] = [
    (
        "r16",
        "mixed semantics",
        {
            "MPJPE": MetricBlock(170.01441588291812, 168.38189484762717),
            "ADD-S": MetricBlock(63.81083307654886, 62.64245755820476),
            "FD hand": MetricBlock(4055.7961526084355, 4033.9662062063917),
            "FD object": MetricBlock(177.04051185655607, 175.27239252663887),
            "JK hand": MetricBlock(361.63251472257934, 364.8245538991932),
            "JK object": MetricBlock(7.122958656141944, 7.4654417851556785),
        },
    ),
    (
        "r16b",
        "mixed semantics",
        {
            "MPJPE": MetricBlock(170.01441588291812, 168.5282751696477),
            "ADD-S": MetricBlock(63.81083307654886, 62.81794121598517),
            "FD hand": MetricBlock(4055.7961526084355, 4034.0845268205144),
            "FD object": MetricBlock(177.04051185655607, 175.58205414139627),
            "JK hand": MetricBlock(361.63251472257934, 364.83072263796316),
            "JK object": MetricBlock(7.122958656141944, 7.407122573606303),
        },
    ),
    (
        "r18",
        "clean-train, mixed test semantics",
        {
            "MPJPE": MetricBlock(170.01441588291812, 174.07160671027356),
            "ADD-S": MetricBlock(63.81083307654886, 62.72663539049796),
            "FD hand": MetricBlock(4055.7961526084355, 4074.48944435444),
            "FD object": MetricBlock(177.04051185655607, 175.46884581829661),
            "JK hand": MetricBlock(361.63251472257934, 362.59735782486564),
            "JK object": MetricBlock(7.122958656141944, 7.32907162845627),
        },
    ),
    (
        "r19*",
        "MANO-aligned semantics",
        {
            "MPJPE": MetricBlock(151.62297539075107, 151.2906491826343),
            "ADD-S": MetricBlock(63.81083307654886, 62.68015157222381),
            "FD hand": MetricBlock(4036.077777694174, 4045.048363489318),
            "FD object": MetricBlock(177.04051185655607, 175.36503400477386),
            "JK hand": MetricBlock(361.63251472257934, 367.2526536942744),
            "JK object": MetricBlock(7.122958656141944, 7.461765471392947),
        },
    ),
]

METRIC_ORDER = ["MPJPE", "ADD-S", "FD hand", "FD object", "JK hand", "JK object"]


def metric_unit(metric_name: str) -> str:
    if metric_name.startswith("JK"):
        return "deg"
    return "mm"


def run_labels() -> list[str]:
    return [f"{name}\n{desc}" for name, desc, _ in RUNS]


def bar_color(delta: float) -> str:
    return "#2E8B57" if delta < 0 else "#C0392B"


def draw_metric_panel(ax, metric_name: str) -> None:
    deltas = np.array([metrics[metric_name].delta for _, _, metrics in RUNS], dtype=float)
    y = np.arange(len(RUNS))
    colors = [bar_color(v) for v in deltas]

    ax.barh(y, deltas, color=colors, height=0.58, edgecolor="none")
    ax.axvline(0.0, color="#7A7A7A", linewidth=1.0)
    ax.set_yticks(y, labels=run_labels(), fontsize=9)
    ax.invert_yaxis()
    ax.set_title(metric_name, fontsize=13, weight="bold")
    ax.set_facecolor("white")
    ax.grid(axis="x", color="#E7E7E7", linewidth=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="x", labelsize=9)

    unit = metric_unit(metric_name)
    span = max(abs(deltas.min()), abs(deltas.max()), 0.5)
    margin = span * 0.26
    ax.set_xlim(-span - margin, span + margin)
    ax.set_xlabel(f"delta vs line baseline ({unit}, lower is better)", fontsize=9)

    for yi, delta in enumerate(deltas):
        ha = "right" if delta < 0 else "left"
        x = delta - span * 0.04 if delta < 0 else delta + span * 0.04
        ax.text(x, yi, f"{delta:+.2f}", va="center", ha=ha, fontsize=9, color="#1F1F1F")


def build_note(output_png_name: str) -> str:
    lines = [
        "# PIOM Run Comparison Figure",
        "",
        f"输出文件：`{output_png_name}`",
        "",
        "## 用法",
        "",
        "- 这是一个 **within-line baseline delta** 图，不是绝对值横比图。",
        "- 颜色含义：绿色表示指标下降（更好），红色表示指标上升（更差）。",
        "- `r19*` 使用 MANO-aligned targets，baseline 语义与 `r16/r16b/r18` 不同。",
        "- 因此：`r19` 只能和它自己的 baseline 做 line 内比较，不能和旧线 baseline 直接横比。",
        "",
        "## 主要结论",
        "",
        "- `r16/r16b`：小幅正向 refinement，但提升有限。",
        "- `r18`：clean-train 过滤并未改善整体结果，反而让 MPJPE 变差。",
        "- `r19`：统一 hand semantic convention 后，全量 MPJPE 只有小幅改善，object 侧更清楚，hand temporal 指标没有改善。",
        "",
        "## 明细",
        "",
    ]
    for run_name, desc, metrics in RUNS:
        lines.append(f"### {run_name} ({desc})")
        for metric_name in METRIC_ORDER:
            block = metrics[metric_name]
            lines.append(
                f"- {metric_name}: baseline `{block.baseline:.3f}` -> finetune `{block.finetune:.3f}` "
                f"(delta `{block.delta:+.3f}` {metric_unit(metric_name)})"
            )
        lines.append("")
    lines.append("## 论文使用建议")
    lines.append("")
    lines.append("- 这张图适合作为运行对照或审计收口图。")
    lines.append("- 如果放正文，建议配合表格使用，而不是单独承担全部结论。")
    lines.append("- 图注里要明确写：`r19` 为 manoaligned line，不能与旧 mixed-semantics baseline 直接横比。")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output_dir", default=str(DEFAULT_OUTPUT_DIR))
    args = ap.parse_args()

    output_dir = Path(args.output_dir)
    output_png = output_dir / "fig4_piom_run_comparison.png"
    output_md = output_dir / "fig4_piom_run_comparison.md"

    output_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 3, figsize=(17.5, 10.5), dpi=200)
    fig.patch.set_facecolor("white")

    for ax, metric_name in zip(axes.flat, METRIC_ORDER):
        draw_metric_panel(ax, metric_name)

    fig.suptitle(
        "PIOM Run Comparison\nWithin-line delta vs baseline (negative is better)",
        fontsize=18,
        weight="bold",
        y=0.98,
    )
    fig.text(
        0.5,
        0.015,
        "* r19 uses MANO-aligned targets; compare only within-line baseline -> finetune delta.",
        ha="center",
        va="bottom",
        fontsize=10,
        color="#444444",
    )
    fig.tight_layout(rect=(0.02, 0.05, 0.98, 0.93))
    fig.savefig(output_png, facecolor="white", bbox_inches="tight")
    plt.close(fig)

    output_md.write_text(build_note(output_png.name), encoding="utf-8")
    print(f"wrote {output_png}")
    print(f"wrote {output_md}")


if __name__ == "__main__":
    main()
