from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

DEFAULT_FONTS = [
    Path("assets/fonts/CCWildWords-Roman.ttf"),
    Path("assets/fonts/AnimeAce.ttf"),
    Path("C:/Windows/Fonts/arial.ttf"),
    Path("C:/Windows/Fonts/calibri.ttf"),
]


def _load_font(size: int, font_path: Path | None = None) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [font_path] if font_path else []
    candidates.extend(DEFAULT_FONTS)
    for p in candidates:
        if p and p.exists():
            try:
                return ImageFont.truetype(str(p), size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def _wrap_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, max_w: int) -> list[str]:
    words = text.split()
    if not words:
        return []
    lines: list[str] = []
    current = words[0]
    for w in words[1:]:
        trial = f"{current} {w}"
        bbox = draw.textbbox((0, 0), trial, font=font)
        if (bbox[2] - bbox[0]) <= max_w:
            current = trial
        else:
            lines.append(current)
            current = w
    lines.append(current)
    return lines


def _fit_font_and_lines(
    draw: ImageDraw.ImageDraw,
    text: str,
    box_w: int,
    box_h: int,
    font_path: Path | None = None,
    max_size: int = 28,
    min_size: int = 11,
) -> tuple[ImageFont.ImageFont, list[str]]:
    pad = 8
    avail_w = max(24, box_w - pad * 2)
    avail_h = max(20, box_h - pad * 2)

    chosen_font = _load_font(min_size, font_path)
    chosen_lines = _wrap_text(draw, text, chosen_font, avail_w)

    for size in range(max_size, min_size - 1, -1):
        font = _load_font(size, font_path)
        lines = _wrap_text(draw, text, font, avail_w)
        if not lines:
            continue
        line_h = int(size * 1.25)
        total_h = len(lines) * line_h
        max_line_w = max((draw.textbbox((0, 0), ln, font=font)[2] - draw.textbbox((0, 0), ln, font=font)[0]) for ln in lines)
        if total_h <= avail_h and max_line_w <= avail_w:
            return font, lines

    return chosen_font, chosen_lines


def _find_boxes_from_bubbles_dir(bubbles_dir: Path, img_size: tuple[int, int]) -> dict[int, tuple[int, int, int, int]]:
    """Repli léger : si translations.json n'a pas de xyxy, cherche les crop sizes dans bubbles_dir."""
    boxes: dict[int, tuple[int, int, int, int]] = {}
    for p in sorted(bubbles_dir.glob("bubble_*.png")):
        m = re.search(r"bubble_(\d+)", p.stem)
        if not m:
            continue
        idx = int(m.group(1))
        try:
            with Image.open(p) as im:
                bw, bh = im.size
            # Position approximative conservée si aucune bbox complète n'est stockée
            boxes[idx] = (0, 0, bw, bh)
        except Exception:
            continue
    return boxes


def typeset_page(
    cleaned_path: str | Path,
    translations_json: str | Path,
    output_path: str | Path,
    *,
    font_path: str | Path | None = None,
    max_font_size: int = 26,
    min_font_size: int = 11,
) -> Path:
    img_p = Path(cleaned_path)
    json_p = Path(translations_json)
    out_p = Path(output_path)

    if not img_p.exists():
        raise FileNotFoundError(f"Image nettoyée introuvable : {img_p}")
    if not json_p.exists():
        raise FileNotFoundError(f"translations.json introuvable : {json_p}")

    img = Image.open(img_p).convert("RGB")
    draw = ImageDraw.Draw(img)
    w, h = img.size

    entries = json.loads(json_p.read_text(encoding="utf-8"))
    fp = Path(font_path) if font_path else None
    fallback_boxes = _find_boxes_from_bubbles_dir(json_p.parent, (w, h))

    for i, item in enumerate(entries, start=1):
        text = (item.get("translation") or "").strip()
        if not text:
            continue
        idx = int(item.get("index", i))
        bbox = item.get("bbox") or item.get("xyxy")

        if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
            x1, y1, x2, y2 = [int(v) for v in bbox]
        else:
            # Repli propre si translations.json ne contient que index/image/translation
            _, _, bw, bh = fallback_boxes.get(idx, (0, 0, w // 2, h // 6))
            x1 = max(12, (w - bw) // 2)
            y1 = max(12, min(h - bh - 12, (i - 1) * (h // max(1, len(entries)))))
            x2 = min(w - 12, x1 + max(120, bw))
            y2 = min(h - 12, y1 + max(60, bh))

        box_w = max(40, x2 - x1)
        box_h = max(30, y2 - y1)
        font, lines = _fit_font_and_lines(
            draw,
            text,
            box_w,
            box_h,
            font_path=fp,
            max_size=max_font_size,
            min_size=min_font_size,
        )

        line_h = int(getattr(font, "size", min_font_size) * 1.25)
        total_h = len(lines) * line_h
        cur_y = y1 + max(4, (box_h - total_h) // 2)

        for ln in lines:
            tb = draw.textbbox((0, 0), ln, font=font)
            lw = tb[2] - tb[0]
            cur_x = x1 + max(4, (box_w - lw) // 2)
            draw.text(
                (cur_x, cur_y),
                ln,
                font=font,
                fill=(15, 15, 15),
                stroke_width=3,
                stroke_fill=(255, 255, 255),
            )
            cur_y += line_h

    out_p.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_p)
    return out_p


def main() -> None:
    parser = argparse.ArgumentParser(description="Typesetting FR sur planche manga nettoyée.")
    parser.add_argument("cleaned_image")
    parser.add_argument("translations_json")
    parser.add_argument("output_image")
    parser.add_argument("--font", default=None)
    parser.add_argument("--max-size", type=int, default=26)
    parser.add_argument("--min-size", type=int, default=11)
    args = parser.parse_args()

    out = typeset_page(
        args.cleaned_image,
        args.translations_json,
        args.output_image,
        font_path=args.font,
        max_font_size=args.max_size,
        min_font_size=args.min_size,
    )
    print(f"OK -> {out}")


if __name__ == "__main__":
    main()
