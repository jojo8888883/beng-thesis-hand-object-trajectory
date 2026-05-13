#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import shutil

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(".")
OUTPUT_DIR = ROOT / "thesis_figures" / "final"
PACKET_DIR = OUTPUT_DIR / "v11_figure_packet_20260423"

OUTPUT_PNG = OUTPUT_DIR / "fig3_2_genvideo_dataset_pipeline_candidate.png"
OUTPUT_MD = OUTPUT_DIR / "fig3_2_genvideo_dataset_pipeline_candidate.md"
PACKET_PNG = PACKET_DIR / "candidate" / "fig3_2__genvideo_dataset_pipeline__candidate.png"

W = 3000
H = 1340


def pick_font(size: int, bold: bool = False):
    candidates = [
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
        "/Library/Fonts/Arial Unicode.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


FONT_TITLE = pick_font(56, bold=True)
FONT_SUBTITLE = pick_font(25)
FONT_SECTION = pick_font(28, bold=True)
FONT_BOX_TITLE = pick_font(31, bold=True)
FONT_BODY = pick_font(20)
FONT_SMALL = pick_font(19)
FONT_TINY = pick_font(17)


def rounded_box(draw: ImageDraw.ImageDraw, xy, fill, outline, width=4, radius=24):
    draw.rounded_rectangle(xy, radius=radius, fill=fill, outline=outline, width=width)


def wrap_text(draw: ImageDraw.ImageDraw, text: str, font, max_width: int) -> list[str]:
    if not text:
        return [""]
    bbox = draw.textbbox((0, 0), text, font=font)
    if bbox[2] - bbox[0] <= max_width:
        return [text]

    out: list[str] = []
    current = ""
    for ch in text:
        candidate = current + ch
        bbox = draw.textbbox((0, 0), candidate, font=font)
        if (bbox[2] - bbox[0]) <= max_width or not current:
            current = candidate
        else:
            out.append(current)
            current = ch
    if current:
        out.append(current)
    return out


def draw_lines(draw: ImageDraw.ImageDraw, x: int, y: int, lines: list[str], font, fill, spacing: int = 8, max_width: int | None = None):
    yy = y
    for line in lines:
        wrapped_lines = [line] if max_width is None else wrap_text(draw, line, font, max_width)
        for wrapped in wrapped_lines:
            draw.text((x, yy), wrapped, font=font, fill=fill)
            bbox = draw.textbbox((x, yy), wrapped, font=font)
            yy += (bbox[3] - bbox[1]) + spacing


def add_box(draw: ImageDraw.ImageDraw, x1: int, y1: int, x2: int, y2: int, title: str, lines: list[str], fill: str, outline: str):
    rounded_box(draw, (x1, y1, x2, y2), fill=fill, outline=outline)
    draw.text((x1 + 24, y1 + 18), title, font=FONT_BOX_TITLE, fill="#1F2933")
    draw_lines(draw, x1 + 26, y1 + 74, lines, FONT_BODY, "#334155", spacing=9, max_width=x2 - x1 - 52)


def add_panel(draw: ImageDraw.ImageDraw, x1: int, y1: int, x2: int, y2: int, title: str, fill: str, outline: str, title_fill: str):
    rounded_box(draw, (x1, y1, x2, y2), fill=fill, outline=outline, width=2, radius=28)
    draw.text((x1 + 18, y1 + 16), title, font=FONT_SECTION, fill=title_fill)


def add_module_box(
    draw: ImageDraw.ImageDraw,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    title: str,
    lines: list[str],
    accent: str,
    fill: str = "#FFFFFF",
    dashed: bool = False,
):
    shadow_xy = (x1 + 8, y1 + 10, x2 + 8, y2 + 10)
    rounded_box(draw, shadow_xy, fill="#A3B3C933", outline="#A3B3C900", width=0, radius=24)
    if dashed:
        rounded_box(draw, (x1, y1, x2, y2), fill=fill, outline="#A3B3C9", width=3, radius=24)
    else:
        rounded_box(draw, (x1, y1, x2, y2), fill=fill, outline=accent, width=3, radius=24)
    rounded_box(draw, (x1 + 18, y1 + 16, x1 + 160, y1 + 62), fill=accent, outline=accent, width=1, radius=20)
    draw.text((x1 + 36, y1 + 27), "MODULE", font=FONT_SMALL, fill="white")
    draw.text((x1 + 24, y1 + 92), title, font=FONT_BOX_TITLE, fill="#1F2933")
    draw_lines(draw, x1 + 26, y1 + 146, lines, FONT_BODY, "#334155", spacing=8, max_width=x2 - x1 - 52)


def add_note_box(draw: ImageDraw.ImageDraw, x1: int, y1: int, x2: int, y2: int, title: str, lines: list[str]):
    rounded_box(draw, (x1, y1, x2, y2), fill="#F8FAFC", outline="#B8C1CC", width=2, radius=20)
    draw.text((x1 + 20, y1 + 14), title, font=FONT_SMALL, fill="#475467")
    draw_lines(draw, x1 + 22, y1 + 48, lines, FONT_TINY, "#667085", spacing=6, max_width=x2 - x1 - 44)


def add_text_box(draw: ImageDraw.ImageDraw, x1: int, y1: int, x2: int, y2: int, lines: list[str], fill="#FFFDF6", outline="#C9B27A"):
    rounded_box(draw, (x1, y1, x2, y2), fill=fill, outline=outline, width=2, radius=18)
    draw_lines(draw, x1 + 18, y1 + 14, lines, FONT_TINY, "#6B7280", spacing=4, max_width=x2 - x1 - 36)


def add_pill(draw: ImageDraw.ImageDraw, x1: int, y1: int, x2: int, y2: int, text: str, fill="#F8FAFC", outline="#B8C1CC"):
    rounded_box(draw, (x1, y1, x2, y2), fill=fill, outline=outline, width=2, radius=20)
    bbox = draw.textbbox((0, 0), text, font=FONT_TINY)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text((x1 + (x2 - x1 - tw) / 2, y1 + (y2 - y1 - th) / 2 - 1), text, font=FONT_TINY, fill="#52606D")


def add_stage_label(draw: ImageDraw.ImageDraw, x1: int, y1: int, x2: int, text: str, fill: str):
    rounded_box(draw, (x1, y1, x2, y1 + 42), fill=fill, outline=fill, width=1, radius=18)
    bbox = draw.textbbox((0, 0), text, font=FONT_SMALL)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text((x1 + (x2 - x1 - tw) / 2, y1 + (42 - th) / 2 - 1), text, font=FONT_SMALL, fill="white")


def add_arrow(draw: ImageDraw.ImageDraw, x1: int, y1: int, x2: int, y2: int, color="#5B6470", width=6, dashed: bool = False, arrow_head: bool = True):
    if dashed:
        dx = x2 - x1
        dy = y2 - y1
        length = max((dx * dx + dy * dy) ** 0.5, 1.0)
        ux, uy = dx / length, dy / length
        dash_len = 18
        gap = 14
        progress = 0.0
        while progress < length:
            a = progress
            b = min(progress + dash_len, length)
            draw.line((x1 + ux * a, y1 + uy * a, x1 + ux * b, y1 + uy * b), fill=color, width=width)
            progress += dash_len + gap
    else:
        draw.line((x1, y1, x2, y2), fill=color, width=width)

    if not arrow_head:
        return

    dx = x2 - x1
    dy = y2 - y1
    length = max((dx * dx + dy * dy) ** 0.5, 1.0)
    ux, uy = dx / length, dy / length
    px, py = -uy, ux
    head_len = 24
    head_w = 12
    tip = (x2, y2)
    left = (x2 - ux * head_len + px * head_w, y2 - uy * head_len + py * head_w)
    right = (x2 - ux * head_len - px * head_w, y2 - uy * head_len - py * head_w)
    draw.polygon([tip, left, right], fill=color)


def add_label(draw: ImageDraw.ImageDraw, x: int, y: int, text: str):
    draw.text((x, y), text, font=FONT_SMALL, fill="#667085")


def build_md() -> str:
    return """# fig3_2_genvideo_dataset_pipeline_candidate

- File: `fig3_2_genvideo_dataset_pipeline_candidate.png`
- Status: candidate
- Role: Chapter 3 generated-video sample construction and coarse filtering flowchart
- Source code alignment:
  - `capture/capture.py`
  - `capture_oneshot/capture_oneshot.py`
  - `main.py`
  - `raw2mp4/raw2mp4.py`
  - `select_mp4/selector.py`
  - `mp4_to_data/mp4_to_data.py`
- Intended message:
  - the 252 generated-video samples come from a real preparation pipeline rather than manual collage
  - the chain includes single-frame reference capture, web-based candidate video generation, optical-flow coarse filtering, and conversion into `gen_dataset`
- Notes:
  - the current implementation relies on a semi-automatic GUI workflow for the web generation stage
  - the figure is styled to align more closely with Figure 3-1 in the thesis-safe asset set
"""


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (PACKET_DIR / "candidate").mkdir(parents=True, exist_ok=True)

    img = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(img)

    rounded_box(draw, (40, 28, 2960, 170), fill="#F8FBFF", outline="#D8E2EE", width=2, radius=34)
    rounded_box(draw, (76, 58, 150, 108), fill="#2F5BD3", outline="#2F5BD3", width=1, radius=18)
    draw.text((90, 70), "CH3", font=FONT_SMALL, fill="white")

    draw.text((200, 52), "图3-2 生成视频样本构建与粗筛流程图", font=FONT_TITLE, fill="#1F2933")
    draw.text(
        (200, 122),
        "Figure 3-2 Pipeline for generated-video sample construction and coarse filtering",
        font=FONT_SUBTITLE,
        fill="#52606D",
    )

    rounded_box(draw, (985, 196, 2015, 244), fill="#F5F7FA", outline="#CBD5E1", width=2, radius=24)
    draw.text((1068, 208), "图意：说明 252 条样本来自真实数据准备链，而非手工拼凑", font=FONT_SMALL, fill="#475467")

    add_panel(draw, 60, 270, 930, 1130, "A. 场景与条件准备", "#FFF7E8", "#E7D7AF", "#8A6D3B")
    add_panel(draw, 990, 270, 1940, 1130, "B. 候选视频生成与粗筛", "#F7F1FF", "#DDCCF4", "#6B4F7A")
    add_panel(draw, 2000, 270, 2940, 1130, "C. 标准化输出与冻结", "#EEF8F4", "#CEE6DB", "#2F6B61")

    add_module_box(
        draw,
        95,
        355,
        455,
        785,
        "单帧参考场景",
        [
            "采集或读取单帧参考场景",
            "代码：capture / capture_oneshot",
            "输出：color、depth、cam_K",
            "作为网页生成参考",
        ],
        accent="#D6A23E",
    )

    add_pill(draw, 110, 830, 220, 884, "color")
    add_pill(draw, 236, 830, 346, 884, "depth")
    add_pill(draw, 362, 830, 472, 884, "cam_K")

    add_module_box(
        draw,
        500,
        470,
        885,
        785,
        "生成条件配置",
        [
            "main.py 指定物体与视角",
            "并更新 prompt",
            "约束：固定相机、抓取动作",
            "以及场景稳定性",
        ],
        accent="#9A74D0",
    )

    add_module_box(
        draw,
        1030,
        355,
        1435,
        785,
        "网页生成",
        [
            "代码：raw2mp4",
            "打开 Firefox 与网页生成器",
            "上传参考图与 prompt",
            "下载 4 个候选 mp4",
            "半自动 GUI 流程",
        ],
        accent="#9A74D0",
    )

    add_module_box(
        draw,
        1495,
        355,
        1895,
        785,
        "候选视频粗筛",
        [
            "代码：select_mp4 / selector",
            "导入最新下载的视频",
            "用光流阈值判断是否为固定镜头",
            "保留 good clips",
            "未通过时返回重试",
        ],
        accent="#9A74D0",
    )

    add_pill(draw, 1148, 830, 1318, 884, "4 个候选 mp4")
    add_pill(draw, 1638, 830, 1768, 884, "good clips")
    add_text_box(
        draw,
        1545,
        902,
        1825,
        958,
        ["若未筛到合适视频", "返回网页生成阶段重新采样"],
        fill="#FFF8E8",
        outline="#C9A24E",
    )

    add_module_box(
        draw,
        2085,
        355,
        2860,
        710,
        "样本标准化输出",
        [
            "代码：mp4_to_data",
            "将 mp4 拆为 rgb 序列",
            "复制 cam_K 与 depth",
            "写入 cad.info / meta.info",
            "形成标准化样本目录",
        ],
        accent="#4E9E8A",
    )

    add_module_box(
        draw,
        2085,
        800,
        2860,
        1035,
        "冻结后的 `gen_dataset` 样本资产",
        [
            "gen_datas/<object>_<view>_<idx>",
            "包含：rgb、cam_K、depth、cad.info",
            "并通过 meta.info 关联模型资产",
            "冻结口径当前为 252 条",
        ],
        accent="#5B8DEF",
    )

    # Arrows
    add_arrow(draw, 455, 625, 500, 625)
    add_arrow(draw, 885, 625, 1030, 625)
    add_arrow(draw, 1435, 625, 1495, 625)
    add_arrow(draw, 1895, 625, 2085, 625)
    add_arrow(draw, 2472, 710, 2472, 800)

    # Retry dashed arrow
    add_arrow(draw, 1695, 785, 1695, 902, dashed=True, color="#A07A2E", width=5, arrow_head=False)
    add_arrow(draw, 1545, 930, 1225, 930, dashed=True, color="#A07A2E", width=5, arrow_head=False)
    add_arrow(draw, 1225, 930, 1225, 785, dashed=True, color="#A07A2E", width=5, arrow_head=True)

    add_note_box(
        draw,
        95,
        980,
        885,
        1085,
        "实现边界",
        [
            "主代码可直接复用 capture_oneshot 中已拍好的单帧参考场景；",
            "网页生成仍依赖半自动 GUI 流程，因此本图强调“真实准备链存在”。",
        ],
    )

    draw.text(
        (100, 1178),
        "注：252 条样本并非手工拼凑，而是来自“参考场景 -> 网页生成 -> 粗筛 -> 标准化输出”的真实数据准备链。",
        font=FONT_SMALL,
        fill="#52606D",
    )

    img.save(OUTPUT_PNG)
    OUTPUT_MD.write_text(build_md(), encoding="utf-8")
    shutil.copy2(OUTPUT_PNG, PACKET_PNG)


if __name__ == "__main__":
    main()
