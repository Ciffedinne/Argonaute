"""Recomposition FR à partir de page.json : écrit final.png dans le dossier de la page."""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from config import ROOT, PipelineConfig
from image_io import imread, imwrite
from mask_utils import region_support
from schemas import IntegrityError, Page, Region, load_page, save_page

OVERFLOW = "debordement"
NOT_ERASED = "non_efface"
NBSP = "\u00a0"
FONT_CANDIDATES = [
    ROOT / "assets" / "fonts" / "comic.ttf",
    Path("C:/Windows/Fonts/comicbd.ttf"),
    Path("C:/Windows/Fonts/arialbd.ttf"),
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
]


def find_font(configured: str) -> Path:
    if configured:
        path = ROOT / configured
        if not path.exists():
            raise FileNotFoundError(f"Police introuvable : {path}")
        return path
    for path in FONT_CANDIDATES:
        if path.exists():
            return path
    raise FileNotFoundError("Aucune police trouvée : renseigner font_path dans la config")


def french_spaces(text: str) -> str:
    text = " ".join(text.split())
    for mark in "!?:;»":
        text = text.replace(f" {mark}", f"{NBSP}{mark}")
    return text.replace("« ", f"«{NBSP}")


def wrap(text: str, font, max_width: int) -> list[str] | None:
    lines: list[str] = []
    for word in text.split(" "):
        if font.getlength(word) > max_width:
            return None
        if lines and font.getlength(f"{lines[-1]} {word}") <= max_width:
            lines[-1] = f"{lines[-1]} {word}"
        else:
            lines.append(word)
    return lines


def fit(text: str, box, font_path: Path, sizes: range, stroke_ratio: float):
    x1, y1, x2, y2 = box
    margin = max(2, round(min(x2 - x1, y2 - y1) * 0.08))
    width, height = max(12, x2 - x1 - 2 * margin), max(12, y2 - y1 - 2 * margin)
    ranges = [sizes]
    if sizes.stop > 9:
        ranges.append(range(max(8, sizes.stop - 1), 7, -1))
    for r in ranges:
        for size in r:
            font = ImageFont.truetype(str(font_path), size)
            stroke = 0 if size <= 9 else round(size * stroke_ratio)
            lines = wrap(text, font, max(8, width - 2 * stroke))
            line_height = round(size * 1.15)
            if lines and len(lines) * line_height + 2 * stroke <= height:
                return font, lines, line_height, stroke
    return None


def _overlap(a, b) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def grow_box(img: np.ndarray, box, obstacles: list, max_grow: float = 1.6):
    height, width = img.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in box]
    x1 = max(0, min(width - 2, x1))
    y1 = max(0, min(height - 2, y1))
    x2 = max(x1 + 1, min(width, x2))
    y2 = max(y1 + 1, min(height, y2))
    background = np.median(img[y1:y2, x1:x2].reshape(-1, 3), axis=0)

    def uniform(pixels) -> bool:
        if pixels.size == 0:
            return False
        diff = np.abs(pixels.astype(np.int16) - background).max(axis=-1)
        return bool((diff <= 20).mean() >= 0.94)

    flat = uniform(img[y1:y2, x1:x2])
    limit_x = int(max(x2 - x1, y2 - y1) * max_grow)
    limit_y = int(max(24, (y2 - y1) * 0.45))
    bounds = (
        max(0, x1 - limit_x),
        max(0, y1 - limit_y),
        min(width, x2 + limit_x),
        min(height, y2 + limit_y),
    )
    current, step = [x1, y1, x2, y2], 4
    for sides in ((0, 2), (1, 3)):
        grown = True
        while grown:
            grown = False
            for side in sides:
                new = current.copy()
                new[side] += -step if side < 2 else step
                if new[0] < bounds[0] or new[1] < bounds[1] or new[2] > bounds[2] or new[3] > bounds[3]:
                    continue
                strip = new.copy()
                strip[(side + 2) % 4] = current[side]
                if any(_overlap(strip, other) for other in obstacles):
                    continue
                if uniform(img[strip[1]:strip[3], strip[0]:strip[2]]):
                    current, grown = new, True
    return tuple(current), background, flat


def _draw(canvas: Image.Image, box, layout, background) -> None:
    font, lines, line_height, stroke = layout
    x1, y1, x2, y2 = box
    luminance = float(background @ np.array([0.114, 0.587, 0.299]))
    fill, outline = ((0, 0, 0), (255, 255, 255)) if luminance > 128 else ((255, 255, 255), (0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    y = y1 + (y2 - y1 - len(lines) * line_height) // 2
    for line in lines:
        draw.text(((x1 + x2) / 2, y + line_height / 2), line, font=font, fill=fill,
                  anchor="mm", stroke_width=stroke, stroke_fill=outline)
        y += line_height


def render_page(
    page: Page,
    source: np.ndarray,
    cleaned: np.ndarray,
    erase_mask: np.ndarray,
    config: PipelineConfig,
) -> tuple[np.ndarray, dict[str, tuple], dict[str, str]]:
    shape = (page.size[1], page.size[0])
    for name, img in (("source", source), ("cleaned", cleaned), ("erase_mask", erase_mask)):
        if img.shape[:2] != shape:
            raise IntegrityError(f"{name} : taille {img.shape[:2]} au lieu de {shape}")

    font_path = find_font(getattr(config, "font_path", "") or getattr(config, "font", ""))
    max_size = max(12, round(page.size[0] * getattr(config, "max_font_ratio", 0.06)))
    min_size = max(10, round(page.size[0] * getattr(config, "min_font_ratio", 0.025)))
    sizes = range(max_size, min_size - 1, -1)

    wanted: list[Region] = [r for r in page.ordered() if r.status == "ok" and r.fr.strip()]
    base = cleaned.copy()
    layouts: dict[str, tuple] = {}
    refused: dict[str, str] = {}
    for region in wanted:
        support = region_support(region, shape, config.support_dilate_ratio) > 0
        if not np.any(erase_mask[support]):
            refused[region.id] = NOT_ERASED
            continue
        obstacles = [r.text_bbox for r in page.regions if r.id != region.id]
        obstacles += page.review_zones + [box for box, _, _ in layouts.values()]
        layout = None
        if not any(_overlap(region.text_bbox, box) for box, _, _ in layouts.values()):
            box, background, flat = grow_box(cleaned, region.text_bbox, obstacles)
            if (box[2] - box[0]) < 68 and (box[3] - box[1]) >= 28:
                ys, xs = np.where(support)
                if xs.size >= 16:
                    sx1, sx2 = int(xs.min()), int(xs.max())
                    sy1, sy2 = int(ys.min()), int(ys.max())
                    cand = [
                        max(0, min(box[0], sx1 - 16)),
                        max(0, min(box[1], sy1 - 8)),
                        min(page.size[0], max(box[2], sx2 + 16)),
                        min(page.size[1], max(box[3], sy2 + 8)),
                    ]
                    if (cand[2] - cand[0]) > (box[2] - box[0]) and not any(_overlap(cand, o) for o in obstacles):
                        box = tuple(cand)
            if (box[2] - box[0]) < 68 and (box[3] - box[1]) >= 28:
                ys, xs = np.where(support)
                if xs.size >= 16:
                    sx1, sx2 = int(xs.min()), int(xs.max())
                    sy1, sy2 = int(ys.min()), int(ys.max())
                    cand = [
                        max(0, min(box[0], sx1 - 16)),
                        max(0, min(box[1], sy1 - 8)),
                        min(page.size[0], max(box[2], sx2 + 16)),
                        min(page.size[1], max(box[3], sy2 + 8)),
                    ]
                    if (cand[2] - cand[0]) > (box[2] - box[0]) and not any(_overlap(cand, o) for o in obstacles):
                        box = tuple(cand)
            stroke_ratio = 0.0 if flat else 0.1
            layout = fit(french_spaces(region.fr), box, font_path, sizes, stroke_ratio)
        if layout is None:
            refused[region.id] = OVERFLOW
            restore = support & (erase_mask > 0)
            base[restore] = source[restore]
            continue
        layouts[region.id] = (box, layout, background)

    canvas = Image.fromarray(cv2.cvtColor(base, cv2.COLOR_BGR2RGB))
    for box, layout, background in layouts.values():
        _draw(canvas, box, layout, background)
    result = cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)
    return result, {rid: item[0] for rid, item in layouts.items()}, refused


def typeset_page(
    source_path: str | Path,
    page_dir: str | Path,
    config: PipelineConfig | None = None,
) -> tuple[Path, dict[str, str]]:
    page_dir = Path(page_dir).resolve()
    run_dir = page_dir.parent
    if config is None:
        config = PipelineConfig.load(run_dir / "config.json")
    page = load_page(page_dir / "page.json", run_id=run_dir.name, source_path=source_path)
    result, _, refused = render_page(
        page,
        imread(source_path),
        imread(page_dir / "cleaned.png"),
        imread(page_dir / "erase_mask.png", cv2.IMREAD_GRAYSCALE),
        config,
    )
    output = page_dir / "final.png"
    imwrite(output, result)
    for region in page.regions:
        flags = [f for f in region.review if f not in (OVERFLOW, NOT_ERASED)]
        region.review = flags + ([refused[region.id]] if region.id in refused else [])
    save_page(page, page_dir / "page.json")
    return output, refused


def main() -> None:
    parser = argparse.ArgumentParser(description="Recompose une page d'un run.")
    parser.add_argument("source", help="image d'origine")
    parser.add_argument("page_dir", help="output/runs/<run_id>/<page>")
    args = parser.parse_args()
    output, refused = typeset_page(args.source, args.page_dir)
    print(f"OK -> {output}")
    for rid, reason in refused.items():
        print(f"  à relire : {rid} ({reason})")


if __name__ == "__main__":
    main()