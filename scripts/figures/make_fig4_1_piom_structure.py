#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import shutil

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(".")
OUTPUT_DIR = ROOT / "thesis_figures" / "final"
PACKET_DIR = OUTPUT_DIR / "v11_figure_packet_20260423"

OUTPUT_PNG = OUTPUT_DIR / "fig4_1_piom_structure_candidate.png"
OUTPUT_MD = OUTPUT_DIR / "fig4_1_piom_structure_candidate.md"
PACKET_PNG = PACKET_DIR / "candidate" / "fig4_1__piom_structure__candidate.png"

W = 3320
H = 1360

BG = "#FFFFFF"
TEXT = "#1F2937"
MUTED = "#64748B"
LINE = "#4D5968"
GREY = "#B9C3CF"

GREEN_FILL = "#EEF7E6"
GREEN_LINE = "#A7C98E"
BLUE_FILL = "#EAF2FF"
BLUE_LINE = "#A9C1E9"
YELLOW_FILL = "#FFF4CF"
YELLOW_LINE = "#DFC56E"
PINK_FILL = "#FCE7E7"
PINK_LINE = "#E4A2A2"
GRAY_FILL = "#F4F6F8"
GRAY_LINE = "#C6CFDA"
TEAL_FILL = "#E8F6F2"
TEAL_LINE = "#90CBBB"

HAND = "#8EBEFF"
SKEL = "#F0B006"
OBJ = "#F39A58"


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


FONT_TITLE = pick_font(54, bold=True)
FONT_SECTION = pick_font(28, bold=True)
FONT_BOX = pick_font(24, bold=True)
FONT_BODY = pick_font(18)
FONT_SMALL = pick_font(16)
FONT_TINY = pick_font(14)


def text_size(draw: ImageDraw.ImageDraw, text: str, font):
    bbox = draw.textbbox((0, 0), text, font=font)
    return bbox[2] - bbox[0], bbox[3] - bbox[1]


def rounded_box(draw: ImageDraw.ImageDraw, xy, fill, outline, width=3, radius=22):
    draw.rounded_rectangle(xy, radius=radius, fill=fill, outline=outline, width=width)


def dashed_line(draw: ImageDraw.ImageDraw, xy, fill, width=3, dash=14, gap=8):
    x1, y1, x2, y2 = xy
    dx = x2 - x1
    dy = y2 - y1
    length = max((dx * dx + dy * dy) ** 0.5, 1.0)
    ux, uy = dx / length, dy / length
    pos = 0.0
    while pos < length:
        a = pos
        b = min(pos + dash, length)
        draw.line((x1 + ux * a, y1 + uy * a, x1 + ux * b, y1 + uy * b), fill=fill, width=width)
        pos += dash + gap


def dashed_rect(draw: ImageDraw.ImageDraw, x1: int, y1: int, x2: int, y2: int, outline: str):
    dashed_line(draw, (x1, y1, x2, y1), outline)
    dashed_line(draw, (x2, y1, x2, y2), outline)
    dashed_line(draw, (x2, y2, x1, y2), outline)
    dashed_line(draw, (x1, y2, x1, y1), outline)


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


def draw_left_text(draw: ImageDraw.ImageDraw, x: int, y: int, width: int, lines: list[str], font, fill: str, spacing: int = 4):
    yy = y
    for item in lines:
        for line in wrap_text(draw, item, font, width):
            draw.text((x, yy), line, font=font, fill=fill)
            yy += text_size(draw, line, font)[1] + spacing
    return yy


def draw_center_text(draw: ImageDraw.ImageDraw, x1: int, x2: int, y: int, text: str, font, fill: str, spacing: int = 4):
    yy = y
    for line in wrap_text(draw, text, font, x2 - x1):
        w, h = text_size(draw, line, font)
        draw.text((x1 + (x2 - x1 - w) / 2, yy), line, font=font, fill=fill)
        yy += h + spacing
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


def module_box(draw: ImageDraw.ImageDraw, x1: int, y1: int, x2: int, y2: int, title: str, subtitle: str, lines: list[str], fill: str, outline: str):
    rounded_box(draw, (x1, y1, x2, y2), fill=fill, outline=outline, width=3, radius=22)
    draw_center_text(draw, x1 + 16, x2 - 16, y1 + 18, title, FONT_BOX, TEXT)
    draw_center_text(draw, x1 + 16, x2 - 16, y1 + 54, subtitle, FONT_SMALL, MUTED)
    draw_left_text(draw, x1 + 18, y1 + 92, x2 - x1 - 36, lines, FONT_BODY, "#344054", spacing=3)


def pill(draw: ImageDraw.ImageDraw, x1: int, y1: int, x2: int, y2: int, text: str):
    rounded_box(draw, (x1, y1, x2, y2), fill="#FFFFFF", outline="#CBD5E1", width=2, radius=16)
    draw_center_text(draw, x1 + 8, x2 - 8, y1 + 8, text, FONT_TINY, MUTED)


def mini_card(draw: ImageDraw.ImageDraw, x: int, y: int, w: int, h: int):
    rounded_box(draw, (x, y, x + w, y + h), fill="#FFFFFF", outline="#A7B0BD", width=2, radius=16)


def draw_axes(draw: ImageDraw.ImageDraw, cx: int, cy: int, scale: int = 22):
    add_arrow(draw, cx, cy, cx + scale, cy, color="#E53935", width=4)
    add_arrow(draw, cx, cy, cx, cy + scale, color="#2E7D32", width=4)
    add_arrow(draw, cx, cy, cx - scale // 2, cy - scale // 2, color="#1565C0", width=4)


def draw_hand_icon(draw: ImageDraw.ImageDraw, x: int, y: int, w: int, h: int):
    dots = [
        (0.18, 0.75), (0.22, 0.69), (0.26, 0.63), (0.31, 0.58), (0.36, 0.53),
        (0.17, 0.66), (0.24, 0.60), (0.30, 0.54), (0.38, 0.47), (0.18, 0.57),
        (0.23, 0.49), (0.29, 0.42), (0.34, 0.36), (0.19, 0.48), (0.24, 0.40),
        (0.29, 0.31), (0.33, 0.21), (0.27, 0.82), (0.34, 0.78), (0.43, 0.76)
    ]
    r = max(2, int(min(w, h) * 0.015))
    for px, py in dots:
        cx = x + int(px * w)
        cy = y + int(py * h)
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=HAND, outline=HAND)
    chains = [
        [(0.58, 0.78), (0.62, 0.66), (0.64, 0.54), (0.65, 0.40), (0.66, 0.24)],
        [(0.54, 0.78), (0.55, 0.63), (0.56, 0.48), (0.57, 0.30), (0.58, 0.14)],
        [(0.49, 0.80), (0.47, 0.65), (0.46, 0.50), (0.45, 0.34), (0.44, 0.18)],
        [(0.43, 0.82), (0.39, 0.69), (0.36, 0.57), (0.33, 0.44), (0.29, 0.32)],
        [(0.39, 0.84), (0.31, 0.77), (0.23, 0.72), (0.16, 0.68)]
    ]
    for chain in chains:
        pts = [(x + int(px * w), y + int(py * h)) for px, py in chain]
        draw.line(pts, fill=SKEL, width=4)


def draw_object_icon(draw: ImageDraw.ImageDraw, x: int, y: int, w: int, h: int):
    outline_pts = [
        (0.24, 0.22), (0.54, 0.18), (0.66, 0.28), (0.63, 0.46), (0.76, 0.54),
        (0.78, 0.72), (0.60, 0.82), (0.28, 0.80), (0.18, 0.66), (0.20, 0.42)
    ]
    pts = [(x + int(px * w), y + int(py * h)) for px, py in outline_pts]
    draw.polygon(pts, fill="#FDE0CC", outline=OBJ)
    for px, py in [(0.28, 0.26), (0.38, 0.22), (0.50, 0.22), (0.59, 0.30), (0.60, 0.40), (0.58, 0.50), (0.67, 0.58), (0.70, 0.70)]:
        cx = x + int(px * w)
        cy = y + int(py * h)
        draw.ellipse((cx - 3, cy - 3, cx + 3, cy + 3), fill=OBJ, outline=OBJ)
    draw_axes(draw, x + int(0.46 * w), y + int(0.58 * h), scale=int(min(w, h) * 0.16))


def draw_fused_icon(draw: ImageDraw.ImageDraw, x: int, y: int, w: int, h: int):
    draw_object_icon(draw, x + int(0.18 * w), y + int(0.08 * h), int(0.62 * w), int(0.78 * h))
    draw_hand_icon(draw, x, y + int(0.18 * h), int(0.58 * w), int(0.70 * h))


def stack(draw: ImageDraw.ImageDraw, x: int, y: int, w: int, h: int, kind: str, label: str, subtitle: str = ""):
    for i, t in enumerate(["t+2", "t+1", "t"]):
        dx = (2 - i) * 22
        dy = i * 18
        mini_card(draw, x + dx, y + dy, w, h)
        if kind == "hand":
            draw_hand_icon(draw, x + dx + 12, y + dy + 12, w - 24, h - 24)
        elif kind == "object":
            draw_object_icon(draw, x + dx + 12, y + dy + 12, w - 24, h - 24)
        else:
            draw_fused_icon(draw, x + dx + 10, y + dy + 10, w - 20, h - 20)
        tw, th = text_size(draw, t, FONT_TINY)
        draw.text((x + dx + w - tw - 10, y + dy + h - th - 8), t, font=FONT_TINY, fill=TEXT)
    draw.text((x + 4, y + h + 48), label, font=FONT_BOX, fill=TEXT)
    if subtitle:
        draw.text((x + 4, y + h + 78), subtitle, font=FONT_BODY, fill=MUTED)


def build_md() -> str:
    return """# fig4_1_piom_structure_candidate

- File: `fig4_1_piom_structure_candidate.png`
- Status: candidate
- Role: Chapter 4 PIOM / trajectory optimization model structure figure
- Note:
  - restored approximately toward the first version drawn after the five-point code/original-figure alignment discussion
"""


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (PACKET_DIR / "candidate").mkdir(parents=True, exist_ok=True)

    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)

    draw.text((40, 24), "图4-1  PIOM 轨迹优化模型结构图", font=FONT_TITLE, fill=TEXT)
    draw.text((44, 84), "按本地代码与 Gen2Real 原图共同整理；主链只保留推理结构，训练期监督在右上角单独呈现。", font=FONT_SMALL, fill=MUTED)

    draw.text((64, 148), "输入解析轨迹", font=FONT_SECTION, fill=TEXT)
    draw.text((1246, 148), "双路 latent token", font=FONT_SECTION, fill=TEXT)
    draw.text((2388, 148), "训练期点云监督", font=FONT_SECTION, fill=TEXT)

    # left panel
    dashed_rect(draw, 28, 190, 466, 1060, GREY)
    stack(draw, 56, 252, 150, 130, "hand", "手部分支", "手点云 + 腕部位姿 + MANO")
    stack(draw, 56, 690, 150, 130, "object", "物体分支", "物点云 + 物体位姿")
    draw.text((272, 366), "⋯", font=FONT_SECTION, fill=MUTED)
    draw.text((272, 806), "⋯", font=FONT_SECTION, fill=MUTED)

    # top main chain
    module_box(draw, 560, 426, 840, 596, "共享点云编码器", "TokenPointNetEncoder", ["手、物两路共用编码器。", "输出两路 token。"], GREEN_FILL, GREEN_LINE)
    pill(draw, 628, 612, 746, 646, "shared weights")

    module_box(draw, 908, 426, 1188, 596, "交叉注意力", "CrossAttentionBlock", ["两路 token 双向交互。", "输出两路 latent token。"], BLUE_FILL, BLUE_LINE)

    dashed_rect(draw, 1260, 350, 1728, 684, GREY)
    stack(draw, 1296, 418, 116, 102, "hand", "h_t")
    stack(draw, 1486, 418, 116, 102, "object", "o_t")

    # bottom main chain
    module_box(draw, 620, 800, 874, 954, "姿态投影", "PoseProjection", ["由位姿特征生成", "1 个 pose token。"], GREEN_FILL, GREEN_LINE)
    module_box(draw, 958, 822, 1160, 952, "融合", "concat", ["拼接两路 latent", "与 pose token。"], GRAY_FILL, GRAY_LINE)
    module_box(draw, 1250, 770, 1542, 974, "位姿-几何对应注意力", "PGCABlock", ["做帧内位姿-几何", "对应建模，输出 z_t。"], YELLOW_FILL, YELLOW_LINE)

    dashed_rect(draw, 1632, 750, 1878, 986, GREY)
    stack(draw, 1664, 792, 116, 102, "fused", "z_t")

    module_box(draw, 1966, 798, 2248, 984, "时序建模", "TemporalTransformer", ["对 z_t 做时序编码。", "dim=128，layers=4。", "max_seq_len=120。"], PINK_FILL, PINK_LINE)
    dashed_rect(draw, 2350, 726, 2826, 1012, GREY)
    stack(draw, 2386, 784, 116, 102, "hand", "优化后的轨迹", "对解析轨迹做残差修正")

    # right top supervision
    dashed_rect(draw, 2420, 218, 2628, 610, GREY)
    stack(draw, 2450, 280, 96, 86, "fused", "目标点云")

    dashed_rect(draw, 2710, 218, 2918, 610, GREY)
    stack(draw, 2740, 280, 96, 86, "fused", "重建点云")

    module_box(draw, 2612, 674, 2952, 864, "点云重建", "training only", ["由优化后的位姿", "重建 hand-object 点云。", "训练期计算重建 / 平滑 / 穿透损失。"], TEAL_FILL, TEAL_LINE)

    # arrows
    add_arrow(draw, 466, 510, 560, 510)
    add_arrow(draw, 466, 794, 620, 794)
    draw.line((560, 510, 560, 794), fill=LINE, width=6)
    add_arrow(draw, 840, 510, 908, 510)
    add_arrow(draw, 1188, 510, 1260, 510)
    add_arrow(draw, 1496, 684, 1496, 822)
    add_arrow(draw, 874, 878, 958, 878)
    add_arrow(draw, 1160, 886, 1250, 886)
    add_arrow(draw, 1542, 886, 1632, 886)
    add_arrow(draw, 1878, 886, 1966, 886)
    add_arrow(draw, 2248, 886, 2350, 886)

    add_arrow(draw, 2544, 414, 2710, 414, color="#666666", width=4)
    add_arrow(draw, 2710, 430, 2544, 430, color="#666666", width=4)
    draw.text((2604, 382), "损失", font=FONT_BOX, fill=TEXT)
    add_arrow(draw, 2812, 726, 2812, 864)
    add_arrow(draw, 2812, 674, 2812, 610)
    draw.text((2630, 884), "由优化轨迹重建点云", font=FONT_SMALL, fill=MUTED)

    footer = "代码对齐：共享 TokenPointNet 编码器 → 双向交叉注意力 → pose token 融合 → PGCA → Temporal Transformer → 残差式轨迹修正；训练期再做点云重建与 rec / smooth / penetration loss。"
    draw_left_text(draw, 40, 1302, W - 80, [footer], FONT_SMALL, MUTED, spacing=4)

    img.save(OUTPUT_PNG)
    OUTPUT_MD.write_text(build_md(), encoding="utf-8")
    shutil.copy2(OUTPUT_PNG, PACKET_PNG)


if __name__ == "__main__":
    main()
