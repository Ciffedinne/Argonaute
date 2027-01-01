"""Orchestration par lot : détection, OCR, traduction, puis effacement."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import cv2
import numpy as np

import detector
from config import ROOT, PipelineConfig
from detector import crop_path, detect_page
from image_io import imread, imwrite
from inpainter import inpaint_image
from mask_utils import find_residue, leftover_ink, supports_union
from ocr import extract_text
from schemas import (Page, apply_translations, atomic_write_text, load_page,
                     new_run_id, save_page)
from translator import missing_names, translate_single

HAS_WORD_CHAR = re.compile(
    r"[A-Za-zÀ-ÖØ-öø-ÿ\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]"
)


def ocr_page(page: Page, page_dir: Path) -> None:
    for region in page.ordered():
        region.ocr = extract_text(crop_path(page_dir, region.id), source_lang=page.lang)
        if not HAS_WORD_CHAR.search(region.ocr):
            region.status = "skipped"


def translate_regions(page: Page, config: PipelineConfig) -> None:
    """Traduit dans l'ordre de lecture, avec les répliques voisines de la page en contexte."""
    wanted = page.translatable_ids()
    regions = [r for r in page.ordered() if r.id in wanted]
    window = config.llm_context_lines
    history: list[tuple[str, str]] = []
    items = []
    for index, region in enumerate(regions):
        french = translate_single(
            region.ocr, source_lang=page.lang, model=config.llm_model,
            temperature=config.llm_temperature, max_retries=config.llm_max_retries,
            seed=config.llm_seed, num_ctx=config.llm_num_ctx, timeout=config.llm_timeout,
            context=history[-window:] if window else None,
            following=[r.ocr for r in regions[index + 1:index + 2]] if window else None)
        items.append((region.id, french))
        if french:
            history.append((region.ocr, french))
    apply_translations(page, items)
    for region in regions:
        flags = [f for f in region.review if f not in ("traduction_rejetee", "glossaire")]
        if not region.fr:
            flags.append("traduction_rejetee")
        elif missing_names(region.ocr, region.fr, page.lang):
            flags.append("glossaire")
        region.review = flags


def clean_page(page: Page, image: Path, page_dir: Path, config: PipelineConfig) -> None:
    """N'efface que les régions qui recevront un texte français."""
    regions = [r for r in page.ordered() if r.status == "ok" and r.fr]
    img = imread(image)
    support = supports_union(regions, img.shape[:2], config.support_dilate_ratio)
    erase = imread(page_dir / "mask.png", cv2.IMREAD_GRAYSCALE) & support
    erase |= leftover_ink(img, regions, img.shape[:2], config.support_dilate_ratio)
    imwrite(page_dir / "erase_mask.png", erase)

    exclude_file = page_dir / "exclude_mask.png"
    exclude = imread(exclude_file, cv2.IMREAD_GRAYSCALE) if exclude_file.exists() else None
    cleaned, _ = inpaint_image(img, erase, config, protect=exclude)
    imwrite(page_dir / "cleaned.png", cleaned)

    if not np.any(erase):
        return
    _, detected, _ = detector._get_detector(config)(cleaned, keep_undetected_mask=True)
    residue = find_residue(detected, regions, config, protect=exclude)
    for region in regions:
        if region.id in residue:
            region.review = [*region.review, "texte_residuel"]



def run(images: list[Path], lang: str, config: PipelineConfig,
        runs_root: Path = ROOT / "output" / "runs") -> Path:
    stems = [p.stem.casefold() for p in images]
    if len(stems) != len(set(stems)):
        raise ValueError("deux pages portent le même nom")
    run_id = new_run_id()
    run_dir = runs_root / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    config.save(run_dir)

    for image in images:
        detect_page(image, run_dir / image.stem, run_id=run_id, lang=lang, config=config)

    stages = (
        lambda page, _image, page_dir: ocr_page(page, page_dir),
        lambda page, _image, _dir: translate_regions(page, config),
        lambda page, image, page_dir: clean_page(page, image, page_dir, config),
    )
    for stage in stages:
        for image in images:
            page_dir = run_dir / image.stem
            page = load_page(page_dir / "page.json", run_id=run_id, source_path=image)
            stage(page, image, page_dir)
            save_page(page, page_dir / "page.json")

    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Pipeline Argonaute.")
    parser.add_argument("lang", choices=["ja", "ko", "en", "zh"])
    parser.add_argument("pages", nargs="+", type=Path)
    parser.add_argument("--config", type=Path, help="config.json d'un run précédent")
    args = parser.parse_args()
    config = PipelineConfig.load(args.config) if args.config else PipelineConfig()
    images = [p.resolve() for p in args.pages]
    print(f"Run terminé -> {run(images, args.lang, config)}")


if __name__ == "__main__":
    main()
