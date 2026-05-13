#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


BG = "white"
PANEL_LABEL_COLOR = (40, 40, 40)
WHITE_THRESH = 248


def load_font(size: int):
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/SFNS.ttf",
    ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def trim_white_margin(image: Image.Image) -> Image.Image:
    rgb = image.convert("RGB")
    px = rgb.load()
    width, height = rgb.size
    xs: list[int] = []
    ys: list[int] = []
    for y in range(height):
        for x in range(width):
            r, g, b = px[x, y]
            if r < WHITE_THRESH or g < WHITE_THRESH or b < WHITE_THRESH:
                xs.append(x)
                ys.append(y)
    if not xs or not ys:
        return image
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    pad = 12
    x0 = max(0, x0 - pad)
    y0 = max(0, y0 - pad)
    x1 = min(width, x1 + pad + 1)
    y1 = min(height, y1 + pad + 1)
    return image.crop((x0, y0, x1, y1))


def main() -> None:
    ap = argparse.ArgumentParser(description="Compose a 2-case generated-video thesis figure")
    ap.add_argument("--image_a", required=True)
    ap.add_argument("--image_b", required=True)
    ap.add_argument("--output_png", required=True)
    ap.add_argument("--output_json", required=True)
    args = ap.parse_args()

    image_a = trim_white_margin(Image.open(Path(args.image_a).resolve()).convert("RGB"))
    image_b = trim_white_margin(Image.open(Path(args.image_b).resolve()).convert("RGB"))

    target_width = max(image_a.width, image_b.width)
    if image_a.width != target_width:
        new_h = round(image_a.height * target_width / image_a.width)
        image_a = image_a.resize((target_width, new_h), Image.Resampling.LANCZOS)
    if image_b.width != target_width:
        new_h = round(image_b.height * target_width / image_b.width)
        image_b = image_b.resize((target_width, new_h), Image.Resampling.LANCZOS)

    margin_x = 24
    margin_y = 18
    gap_y = 18
    label_h = 30
    canvas_w = target_width + margin_x * 2
    canvas_h = margin_y * 2 + label_h * 2 + gap_y + image_a.height + image_b.height

    canvas = Image.new("RGB", (canvas_w, canvas_h), BG)
    draw = ImageDraw.Draw(canvas)
    font = load_font(28)

    y = margin_y
    draw.text((margin_x, y), "(a)", fill=PANEL_LABEL_COLOR, font=font)
    y += label_h
    canvas.paste(image_a, (margin_x, y))
    y += image_a.height + gap_y
    draw.text((margin_x, y), "(b)", fill=PANEL_LABEL_COLOR, font=font)
    y += label_h
    canvas.paste(image_b, (margin_x, y))

    output_png = Path(args.output_png).resolve()
    output_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_png)

    payload = {
        "image_a": str(Path(args.image_a).resolve()),
        "image_b": str(Path(args.image_b).resolve()),
        "output_png": str(output_png),
    }
    Path(args.output_json).resolve().write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
