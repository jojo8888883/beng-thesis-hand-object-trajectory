#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


OUTPUT_DIR = Path("./thesis_figures")
OUTPUT_PNG = OUTPUT_DIR / "fig3_1_pipeline_overview.png"
OUTPUT_MD = OUTPUT_DIR / "fig3_1_pipeline_overview.md"

W = 2600
H = 1500


def pick_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = []
    if bold:
        candidates.extend(
            [
                "/System/Library/Fonts/PingFang.ttc",
                "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
                "/Library/Fonts/Arial Unicode.ttf",
            ]
        )
    else:
        candidates.extend(
            [
                "/System/Library/Fonts/PingFang.ttc",
                "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
                "/Library/Fonts/Arial Unicode.ttf",
            ]
        )
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


FONT_TITLE = pick_font(54, bold=True)
FONT_SUBTITLE = pick_font(24)
FONT_SECTION = pick_font(28, bold=True)
FONT_BOX_TITLE = pick_font(30, bold=True)
FONT_BODY = pick_font(22)
FONT_SMALL = pick_font(19)


def rounded_box(draw: ImageDraw.ImageDraw, xy, fill, outline, width=4, radius=26, dash: bool = False):
    if not dash:
        draw.rounded_rectangle(xy, radius=radius, fill=fill, outline=outline, width=width)
        return
    x1, y1, x2, y2 = xy
    draw.rounded_rectangle(xy, radius=radius, fill=fill, outline=None, width=0)
    dash_len = 18
    gap = 12
    # top
    x = x1 + radius
    while x < x2 - radius:
        draw.line((x, y1, min(x + dash_len, x2 - radius), y1), fill=outline, width=width)
        draw.line((x, y2, min(x + dash_len, x2 - radius), y2), fill=outline, width=width)
        x += dash_len + gap
    y = y1 + radius
    while y < y2 - radius:
        draw.line((x1, y, x1, min(y + dash_len, y2 - radius)), fill=outline, width=width)
        draw.line((x2, y, x2, min(y + dash_len, y2 - radius)), fill=outline, width=width)
        y += dash_len + gap


def draw_multiline(draw: ImageDraw.ImageDraw, x: int, y: int, lines: list[str], font, fill, spacing: int = 8):
    yy = y
    for line in lines:
        draw.text((x, yy), line, font=font, fill=fill)
        bbox = draw.textbbox((x, yy), line, font=font)
        yy += (bbox[3] - bbox[1]) + spacing


def add_box(draw, x1, y1, x2, y2, title, lines, fill, outline, dashed=False):
    rounded_box(draw, (x1, y1, x2, y2), fill=fill, outline=outline, dash=dashed)
    draw.text((x1 + 24, y1 + 18), title, font=FONT_BOX_TITLE, fill="#1F2933")
    draw_multiline(draw, x1 + 26, y1 + 74, lines, FONT_BODY, "#334155", spacing=9)


def add_pill(draw, x1, y1, x2, y2, text):
    rounded_box(draw, (x1, y1, x2, y2), fill="#F5F7FA", outline="#B8C1CC", width=2, radius=28)
    bbox = draw.textbbox((0, 0), text, font=FONT_SMALL)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text((x1 + (x2 - x1 - tw) / 2, y1 + (y2 - y1 - th) / 2 - 2), text, font=FONT_SMALL, fill="#52606D")


def add_arrow(draw, x1, y1, x2, y2, color="#5B6470", width=6, dashed=False):
    if not dashed:
        draw.line((x1, y1, x2, y2), fill=color, width=width)
    else:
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
    # arrow head
    dx = x2 - x1
    dy = y2 - y1
    length = max((dx * dx + dy * dy) ** 0.5, 1.0)
    ux, uy = dx / length, dy / length
    px, py = -uy, ux
    head_len = 22
    head_w = 10
    tip = (x2, y2)
    left = (x2 - ux * head_len + px * head_w, y2 - uy * head_len + py * head_w)
    right = (x2 - ux * head_len - px * head_w, y2 - uy * head_len - py * head_w)
    draw.polygon([tip, left, right], fill=color)


def build_md() -> str:
    return """# Figure 3-1 Pipeline Overview

## 图中各模块含义

- `输入与来源`：表示本文所研究的任务场景以上游生成视频样本或示教视频为来源，后续方法实际消费的是 RGB 视频帧；第一帧深度图、相机内参与 CAD 信息只作为辅助输入元素。
- `上游解析模块`：依次表示视频深度估计（DAV）、手部三维重建（HaMeR）与物体 6D 位姿估计（FoundationPose）。
- `中间表示构建`：强调本文主体之一，即将多源解析结果进行坐标统一与时序同步，形成原始手–物联合轨迹，并进一步整理为标准化数据组织。
- `轨迹优化`：对应 PIOM / 物理一致性手–物轨迹优化模块，是本文方法链中的核心优化环节。
- `评估与后续接口`：左侧为本文实际使用的双结果线离线评估，包括旧 mixed-semantics 线与 MANO-aligned r19 线；最右侧的动作映射与策略学习接口被明确标成 future interface，仅表示后续衔接方向。

## 为什么适合放第 3 章

- 这张图服务于方法链说明和研究边界交代，而不是结果证明。
- 它能够把“输入来源—解析—标准化中间表示—轨迹优化—评估与后续接口”的全文主线压缩到一张图中。
- 它还能明确区分本文主体实验与后续接口模块，避免把未完成的下游链路误写成已验证结果。

## 这张图最适合支持什么结论

- 适合支持“本文核心在于标准化手–物轨迹中间表示构建与轨迹优化”。
- 适合支持“生成视频是上游来源与问题场景，而不是整篇论文都在做视频生成”。
- 适合支持“双结果线评估”是评估分支，而不是新的模型模块。

## 不适合支持什么结论

- 不适合证明优化效果强弱。
- 不适合证明下游动作映射或策略学习已经完成实验验证。
- 不适合替代第四章的主结果表和定性结果图。

## 放置建议

- 更适合放在第 3 章 `3.1` 前。
- 原因是它承担的是方法总览与边界定义功能，放在方法章开头比放在第一章末尾更有直接衔接作用。
"""


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    img = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(img)

    # Title
    draw.text((100, 52), "图3-1 手–物轨迹解析与优化总体流程图", font=FONT_TITLE, fill="#1F2933")
    draw.text(
        (100, 120),
        "Figure 3-1 Overall pipeline of hand-object trajectory parsing and optimization",
        font=FONT_SUBTITLE,
        fill="#52606D",
    )

    # Section labels
    draw.text((110, 210), "A. 输入与来源", font=FONT_SECTION, fill="#8A6D3B")
    draw.text((590, 210), "B. 上游解析模块", font=FONT_SECTION, fill="#6B4F7A")
    draw.text((590, 725), "C. 中间表示构建", font=FONT_SECTION, fill="#2F6B61")
    draw.text((1670, 210), "D. 轨迹优化", font=FONT_SECTION, fill="#8A3B56")
    draw.text((2055, 210), "E. 评估与后续接口", font=FONT_SECTION, fill="#365C8D")

    # A
    add_box(
        draw,
        95,
        255,
        455,
        745,
        "生成视频来源与输入",
        [
            "• 生成视频样本 / 示教视频",
            "• RGB 视频帧",
            "",
            "研究边界：",
            "生成视频提供上游场景与轨迹来源，",
            "并不构成本文主体实验本身",
        ],
        fill="#FFF7E8",
        outline="#D6A23E",
    )
    add_pill(draw, 112, 790, 242, 848, "第一帧深度图")
    add_pill(draw, 258, 790, 388, 848, "相机内参")
    add_pill(draw, 185, 865, 315, 923, "CAD 信息")

    # B
    add_box(
        draw,
        565,
        305,
        805,
        575,
        "DAV",
        ["视频深度估计", "Depth estimation"],
        fill="#F6EEFF",
        outline="#9A74D0",
    )
    add_box(
        draw,
        850,
        305,
        1090,
        575,
        "HaMeR",
        ["手部三维重建", "3D hand reconstruction"],
        fill="#F6EEFF",
        outline="#9A74D0",
    )
    add_box(
        draw,
        1135,
        305,
        1425,
        575,
        "FoundationPose",
        ["物体 6D 位姿估计", "6D object pose estimation"],
        fill="#F6EEFF",
        outline="#9A74D0",
    )

    # C
    add_box(
        draw,
        565,
        785,
        1425,
        1135,
        "标准化手–物轨迹中间表示",
        [
            "• 坐标统一",
            "• 时序同步",
            "• 原始手–物联合轨迹",
            "• 标准化数据组织（reference / parsed / manifests）",
        ],
        fill="#EAF7F3",
        outline="#4E9E8A",
    )

    # D
    add_box(
        draw,
        1640,
        360,
        1985,
        835,
        "PIOM / 物理一致性\n手–物轨迹优化",
        [
            "• 两阶段训练",
            "• 对解析轨迹进行修正",
            "• 生成可离线评估的优化轨迹",
        ],
        fill="#FCECEF",
        outline="#C76688",
    )

    # E
    add_box(
        draw,
        2035,
        305,
        2485,
        705,
        "双结果线离线评估",
        [
            "• 旧 mixed-semantics 线",
            "• MANO-aligned r19 线",
            "",
            "指标：MPJPE / ADD-S /",
            "FD(hand) / FD(object)",
        ],
        fill="#EEF5FF",
        outline="#6B93C7",
    )
    add_box(
        draw,
        2035,
        815,
        2485,
        1050,
        "下游接口 / Future interface",
        [
            "动作映射",
            "策略学习接口",
        ],
        fill="#F7F9FB",
        outline="#A7B1BD",
        dashed=True,
    )

    # Research subject band
    add_box(
        draw,
        740,
        122,
        1900,
        185,
        "研究主体",
        ["标准化中间表示构建 + 轨迹优化 + 线内离线评估"],
        fill="#F8FAFC",
        outline="#CBD2D9",
    )

    # Arrows
    add_arrow(draw, 455, 500, 565, 440)
    add_arrow(draw, 805, 440, 850, 440)
    add_arrow(draw, 1090, 440, 1135, 440)
    add_arrow(draw, 685, 575, 825, 785)
    add_arrow(draw, 970, 575, 995, 785)
    add_arrow(draw, 1280, 575, 1170, 785)
    add_arrow(draw, 1425, 960, 1640, 635)
    add_arrow(draw, 1985, 520, 2035, 505)
    add_arrow(draw, 2260, 705, 2260, 815, color="#7B8794", dashed=True)

    img.save(OUTPUT_PNG, format="PNG")
    OUTPUT_MD.write_text(build_md(), encoding="utf-8")
    print(f"wrote {OUTPUT_PNG}")
    print(f"wrote {OUTPUT_MD}")


if __name__ == "__main__":
    main()
