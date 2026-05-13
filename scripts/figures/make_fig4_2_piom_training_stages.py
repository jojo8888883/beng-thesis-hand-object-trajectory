#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import shutil

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(".")
OUTPUT_DIR = ROOT / "thesis_figures" / "final"
PACKET_DIR = OUTPUT_DIR / "v11_figure_packet_20260423"

OUTPUT_PNG = OUTPUT_DIR / "fig4_2_piom_training_stages_candidate.png"
OUTPUT_MD = OUTPUT_DIR / "fig4_2_piom_training_stages_candidate.md"
PACKET_PNG = PACKET_DIR / "candidate" / "fig4_2__piom_training_stages__candidate.png"
INDEX_MD = PACKET_DIR / "V11_FIGURE_INDEX.md"

W = 3200
H = 1580

BG = "#FFFFFF"
TEXT = "#1F2937"
MUTED = "#667085"
LINE = "#506070"

PANEL_FILL = "#F8FBFF"
PANEL_LINE = "#D6E2F0"
GT_FILL = "#FFE4BE"
GT_LINE = "#E1A84E"
STAGE1_FILL = "#FFF5D8"
STAGE1_LINE = "#E4B94A"
STAGE2_FILL = "#EDF6FF"
STAGE2_LINE = "#7AA8E6"
MODEL_FILL = "#EAF0FF"
MODEL_LINE = "#89A4E0"
PRED_FILL = "#FFF0E2"
PRED_LINE = "#E39D4C"
LOOP = "#FFCB2C"


def pick_font(size: int, bold: bool = False):
    candidates = [
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
        "/Library/Fonts/Arial Unicode.ttf",
    ]
    index = 1 if bold else 0
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size, index=index)
            except Exception:
                try:
                    return ImageFont.truetype(path, size=size)
                except Exception:
                    continue
    return ImageFont.load_default()


FONT_TITLE = pick_font(56, bold=True)
FONT_SUB = pick_font(22)
FONT_SECTION = pick_font(28, bold=True)
FONT_BOX = pick_font(30, bold=True)
FONT_BODY = pick_font(20)
FONT_SMALL = pick_font(18)
FONT_TINY = pick_font(16)


def text_size(draw: ImageDraw.ImageDraw, text: str, font):
    bbox = draw.textbbox((0, 0), text, font=font)
    return bbox[2] - bbox[0], bbox[3] - bbox[1]


def rounded_box(draw: ImageDraw.ImageDraw, xy, fill, outline, width=3, radius=24):
    draw.rounded_rectangle(xy, radius=radius, fill=fill, outline=outline, width=width)


def wrap_text(draw: ImageDraw.ImageDraw, text: str, font, max_width: int) -> list[str]:
    if not text:
        return [""]
    lines = []
    current = ""
    for ch in text:
        test = current + ch
        if text_size(draw, test, font)[0] <= max_width or not current:
            current = test
        else:
            lines.append(current)
            current = ch
    if current:
        lines.append(current)
    return lines


def draw_center_text(draw: ImageDraw.ImageDraw, x1: int, x2: int, y: int, text: str, font, fill: str, spacing: int = 4):
    yy = y
    for line in wrap_text(draw, text, font, x2 - x1):
        w, h = text_size(draw, line, font)
        draw.text((x1 + (x2 - x1 - w) / 2, yy), line, font=font, fill=fill)
        yy += h + spacing
    return yy


def draw_left_text(draw: ImageDraw.ImageDraw, x: int, y: int, width: int, lines: list[str], font, fill: str, spacing: int = 4):
    yy = y
    for item in lines:
        for line in wrap_text(draw, item, font, width):
            draw.text((x, yy), line, font=font, fill=fill)
            yy += text_size(draw, line, font)[1] + spacing
    return yy


def add_arrow(draw: ImageDraw.ImageDraw, x1: int, y1: int, x2: int, y2: int, color=LINE, width: int = 6):
    draw.line((x1, y1, x2, y2), fill=color, width=width)
    dx = x2 - x1
    dy = y2 - y1
    length = max((dx * dx + dy * dy) ** 0.5, 1.0)
    ux, uy = dx / length, dy / length
    px, py = -uy, ux
    head_len = 18
    head_w = 8
    tip = (x2, y2)
    left = (x2 - ux * head_len + px * head_w, y2 - uy * head_len + py * head_w)
    right = (x2 - ux * head_len - px * head_w, y2 - uy * head_len - py * head_w)
    draw.polygon([tip, left, right], fill=color)


def add_dashed_arrow(draw: ImageDraw.ImageDraw, x1: int, y1: int, x2: int, y2: int, color=LINE, width: int = 4, dash=16, gap=10):
    dx = x2 - x1
    dy = y2 - y1
    length = max((dx * dx + dy * dy) ** 0.5, 1.0)
    ux, uy = dx / length, dy / length
    pos = 0.0
    while pos < length:
        a = pos
        b = min(pos + dash, length)
        draw.line((x1 + ux * a, y1 + uy * a, x1 + ux * b, y1 + uy * b), fill=color, width=width)
        pos += dash + gap
    add_arrow(draw, x2 - ux * 20, y2 - uy * 20, x2, y2, color=color, width=width)


def add_box(draw: ImageDraw.ImageDraw, x1, y1, x2, y2, title, subtitle, body, fill, outline):
    rounded_box(draw, (x1, y1, x2, y2), fill=fill, outline=outline, width=3, radius=22)
    draw_center_text(draw, x1 + 16, x2 - 16, y1 + 18, title, FONT_BOX, TEXT)
    draw_center_text(draw, x1 + 16, x2 - 16, y1 + 62, subtitle, FONT_SMALL, MUTED)
    if body:
        draw_left_text(draw, x1 + 20, y1 + 108, x2 - x1 - 40, body, FONT_BODY, "#344054", spacing=3)


def add_loop(draw: ImageDraw.ImageDraw, cx: int, cy: int, r: int, label1: str, label2: str):
    # draw a near circle with two arrow heads
    bbox = (cx - r, cy - r, cx + r, cy + r)
    draw.arc(bbox, start=40, end=320, fill=LOOP, width=16)
    add_arrow(draw, cx + int(r * 0.62), cy + int(r * 0.52), cx + int(r * 0.75), cy + int(r * 0.20), color=LOOP, width=8)
    add_arrow(draw, cx - int(r * 0.62), cy - int(r * 0.52), cx - int(r * 0.74), cy - int(r * 0.20), color=LOOP, width=8)
    draw_center_text(draw, cx - r - 10, cx + r + 10, cy - 10, label1, FONT_BODY, "#6F958D")
    draw_center_text(draw, cx - r - 10, cx + r + 10, cy + 20, label2, FONT_BODY, "#6F958D")


def build_md() -> str:
    return """# fig4_2_piom_training_stages_candidate

- File: `fig4_2_piom_training_stages_candidate.png`
- Status: candidate
- Role: Chapter 4 two-stage PIOM training figure
- Source alignment:
  - local Gen2Real `PIOM_train.png`
  - local code semantics:
    - stage 1 loads `perturbed_sequence_file -> gt_sequence_file`
    - stage 2 loads `parsed_sequence_file -> gt_sequence_file`
- Figure intent:
  - explain what Stage 1 learns
  - explain what Stage 2 learns
  - keep GT supervision contract explicit
"""


def update_index() -> None:
    if not INDEX_MD.exists():
        return
    text = INDEX_MD.read_text(encoding="utf-8")
    row = "| Figure 4-2 | candidate | `candidate/fig4_2__piom_training_stages__candidate.png` | Two-stage PIOM training flow (Stage 1 / Stage 2) | `./thesis_figures/final/fig4_2_piom_training_stages_candidate.png` |"
    if row in text:
        return
    marker = "| Figure 4-3 | formal |"
    if marker in text:
        text = text.replace(marker, row + "\n" + marker)
    else:
        text += "\n" + row + "\n"
    INDEX_MD.write_text(text, encoding="utf-8")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (PACKET_DIR / "candidate").mkdir(parents=True, exist_ok=True)

    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)

    # header
    rounded_box(draw, (36, 28, 3164, 164), fill=PANEL_FILL, outline=PANEL_LINE, width=2, radius=30)
    rounded_box(draw, (72, 58, 148, 108), fill="#2F5BD3", outline="#2F5BD3", width=1, radius=18)
    draw.text((88, 70), "CH4", font=FONT_TINY, fill="white")
    draw.text((198, 50), "图4-2 PIOM 两阶段训练流程图", font=FONT_TITLE, fill=TEXT)
    draw.text((198, 118), "Figure 4-2 Two-stage PIOM training flow", font=FONT_SUB, fill=MUTED)

    rounded_box(draw, (1030, 186, 2170, 238), fill="#F4F7FB", outline="#D7E0EA", width=2, radius=20)
    draw_center_text(draw, 1060, 2140, 198, "图意：说明 Stage 1 与 Stage 2 分别以什么输入训练 PIOM，并都回到 GT 轨迹监督。", FONT_SMALL, MUTED)

    # central GT / prediction
    add_box(draw, 1210, 308, 2010, 444, "GT 轨迹", "Ground-Truth Trajectory", ["作为两阶段训练的共同监督目标。"], GT_FILL, GT_LINE)
    add_box(draw, 1348, 610, 1868, 748, "预测轨迹", "Predicted Trajectory", ["PIOM 输出的优化后轨迹序列。"], PRED_FILL, PRED_LINE)
    add_box(draw, 1368, 820, 1848, 994, "PIOM", "Physics-Informed Optimization Model", ["共享同一模型结构；Stage 1 预训练，Stage 2 微调。"], MODEL_FILL, MODEL_LINE)

    add_dashed_arrow(draw, 1610, 444, 1610, 610, color="#333333", width=4)
    draw.text((1522, 500), "Loss", font=FONT_BODY, fill=TEXT)
    draw.text((1500, 530), "Only Training", font=FONT_TINY, fill=MUTED)
    add_arrow(draw, 1610, 820, 1610, 748)

    # Stage 1 panel
    rounded_box(draw, (64, 286, 1114, 1250), fill="#FFFDF5", outline="#EFE3BE", width=2, radius=28)
    rounded_box(draw, (98, 320, 350, 376), fill="#D69E12", outline="#D69E12", width=1, radius=20)
    draw.text((120, 334), "Stage 1 预训练", font=FONT_SECTION, fill="white")

    add_box(draw, 118, 470, 486, 622, "扰动生成", "Add Noise / Perturbation", ["以 GT 轨迹为基础施加扰动，", "构造训练输入。"], STAGE1_FILL, STAGE1_LINE)
    add_box(draw, 118, 846, 486, 1014, "扰动轨迹", "Perturbed Trajectory", ["对应 `perturbed_sequence_file`。"], STAGE1_FILL, STAGE1_LINE)
    add_loop(draw, 782, 824, 92, "Stage 1", "扰动 -> GT")

    add_arrow(draw, 1210, 376, 486, 376)
    add_arrow(draw, 302, 622, 302, 846)
    add_arrow(draw, 486, 930, 1368, 930)

    # Stage 2 panel
    rounded_box(draw, (2088, 286, 3156, 1250), fill="#F7FBFF", outline="#D5E4F5", width=2, radius=28)
    rounded_box(draw, (2122, 320, 2358, 376), fill="#4F88DE", outline="#4F88DE", width=1, radius=20)
    draw.text((2146, 334), "Stage 2 微调", font=FONT_SECTION, fill="white")

    add_box(draw, 2192, 444, 3040, 590, "对应 GT 的视频帧", "Video Frames", ["与 GT 轨迹一一对应的视频帧，", "进入上游姿态解析流程。"], STAGE2_FILL, STAGE2_LINE)
    add_box(draw, 2304, 684, 2928, 840, "上游姿态解析", "Pose Estimation Pipeline", ["视频 -> 手部 / 物体位姿解析。"], STAGE2_FILL, STAGE2_LINE)
    add_box(draw, 2304, 946, 2928, 1114, "解析轨迹", "Parsed Trajectory", ["对应 `parsed_sequence_file`。"], STAGE2_FILL, STAGE2_LINE)
    add_loop(draw, 2516, 824, 92, "Stage 2", "解析 -> GT")

    add_arrow(draw, 2516, 590, 2516, 684)
    add_arrow(draw, 2516, 840, 2516, 946)
    add_arrow(draw, 2304, 1030, 1848, 930)
    add_arrow(draw, 2192, 516, 2010, 376)

    # GT to both stages visual relation
    add_arrow(draw, 1210, 376, 1122, 376)
    add_arrow(draw, 2010, 376, 2088, 376)
    draw.text((640, 250), "Stage 1 学习：从扰动轨迹恢复到 GT 轨迹", font=FONT_SMALL, fill=MUTED)
    draw.text((2208, 250), "Stage 2 学习：从解析轨迹校正到 GT 轨迹", font=FONT_SMALL, fill=MUTED)

    # note
    note = "代码对齐：预训练样本加载 `perturbed_sequence_file -> gt_sequence_file`；微调样本加载 `parsed_sequence_file -> gt_sequence_file`。两阶段共享 PIOM 结构，差异主要在输入轨迹来源。"
    draw_left_text(draw, 72, 1302, W - 144, [note], FONT_SMALL, MUTED, spacing=4)

    img.save(OUTPUT_PNG)
    OUTPUT_MD.write_text(build_md(), encoding="utf-8")
    shutil.copy2(OUTPUT_PNG, PACKET_PNG)
    update_index()


if __name__ == "__main__":
    main()
