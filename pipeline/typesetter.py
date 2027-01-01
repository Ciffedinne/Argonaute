"""Recomposition FR à partir de page.json : écrit final.png dans le dossier de la page."""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from config import ROOT, PipelineConfig
from image_io import imread, imwrite
from layout import Layout, fit_area, footprint_area, usable_area
from mask_utils import duplicate_ids, region_support
from schemas import IntegrityError, Page, Region, load_page, save_page

OVERFLOW = "debordement"
DUPLICATE = "doublon"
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
    text = re.sub(r"(?<=[^\W\d_])([!?]+)", rf"{NBSP}\1", text)  # « Quoi?! » -> « Quoi ?! »
    for mark in "!?:;»":
        text = text.replace(f" {mark}", f"{NBSP}{mark}")
    return text.replace("« ", f"«{NBSP}")


def _draw(canvas: Image.Image, layout: Layout, background) -> None:
    luminance = float(background @ np.array([0.114, 0.587, 0.299]))
    fill, outline = ((0, 0, 0), (255, 255, 255)) if luminance > 128 else ((255, 255, 255), (0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    for text, x, y in layout.lines:
        draw.text((x, y), text, font=layout.font, fill=fill, anchor="mm",
                  stroke_width=layout.stroke, stroke_fill=outline)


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
    # Les petites pages sont composées agrandies : le texte reste net et se règle plus finement.
    scale = max(1, -(-config.output_min_width // page.size[0]))
    height, width = shape[0] * scale, shape[1] * scale

    def enlarge(img, method=cv2.INTER_LANCZOS4):
        return img if scale == 1 else cv2.resize(img, (width, height), interpolation=method)

    source, cleaned = enlarge(source), enlarge(cleaned)
    erase_mask = enlarge(erase_mask, cv2.INTER_NEAREST)
    zones = [tuple(v * scale for v in zone) for zone in page.review_zones]
    max_size = max(12, round(width * 0.06))
    min_size = max(10, round(width * 0.025))
    floor_size = max(8, round(width * 0.012))  # en dessous, illisible

    duplicates = duplicate_ids(page.regions, shape)
    unique = [r for r in page.ordered() if r.id not in duplicates]
    wanted: list[Region] = [r for r in unique if r.status == "ok" and r.fr.strip()]
    supports = {r.id: enlarge(region_support(r, shape, config.support_dilate_ratio),
                              cv2.INTER_NEAREST) > 0 for r in unique}
    base = cleaned.copy()
    layouts: dict[str, tuple] = {}
    refused: dict[str, str] = {rid: DUPLICATE for rid in duplicates}
    for region in wanted:
        support = supports[region.id]
        if not np.any(erase_mask[support]):
            refused[region.id] = NOT_ERASED
            continue
        others = np.zeros((height, width), bool)
        for rid, other in supports.items():
            if rid != region.id:
                others |= other
        area = usable_area(cleaned, support, others, zones)
        background = np.median(cleaned[support], axis=0)
        flat = area.any() and (np.abs(cleaned[area] - background).max(axis=1) <= 20).mean() >= 0.94
        layout = fit_area(french_spaces(region.fr), area, font_path, min_size, max_size,
                          0.0 if flat else 0.1, floor=floor_size)
        if layout is None:  # texte hors bulle : réécrire à la place de l'original
            area = footprint_area(cleaned, support, others, zones)
            layout = fit_area(french_spaces(region.fr), area, font_path, min_size, max_size,
                              0.12, halo=True, floor=floor_size)
        if layout is None:
            refused[region.id] = OVERFLOW
            restore = support & (erase_mask > 0)
            base[restore] = source[restore]
            continue
        layouts[region.id] = (layout, background)

    canvas = Image.fromarray(cv2.cvtColor(base, cv2.COLOR_BGR2RGB))
    for layout, background in layouts.values():
        _draw(canvas, layout, background)
    result = cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)
    return result, {rid: tuple(v // scale for v in item[0].box) for rid, item in layouts.items()}, refused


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
        flags = [f for f in region.review if f not in (OVERFLOW, NOT_ERASED, DUPLICATE)]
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