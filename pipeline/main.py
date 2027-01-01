"""Orchestration par lot : d?tection, puis OCR, puis traduction."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from config import ROOT, PipelineConfig
from detector import crop_path, detect_page
from ocr import extract_text
from schemas import (Page, apply_translations, atomic_write_text, load_page,
                     new_run_id, save_page)
from translator import translate_single

HAS_WORD_CHAR = re.compile(
    r"[A-Za-z?-??-??-?\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]"
)


def ocr_page(page: Page, page_dir: Path) -> None:
    for region in page.ordered():
        region.ocr = extract_text(crop_path(page_dir, region.id), source_lang=page.lang)
        if not HAS_WORD_CHAR.search(region.ocr):
            region.status = "skipped"


def translate_regions(page: Page, config: PipelineConfig) -> None:
    wanted = page.translatable_ids()
    items = [
        (r.id, translate_single(
            r.ocr, source_lang=page.lang, model=config.llm_model,
            temperature=config.llm_temperature, max_retries=config.llm_max_retries))
        for r in page.ordered() if r.id in wanted
    ]
    apply_translations(page, items)


def export_legacy(page: Page, page_dir: Path) -> None:
    """translations.json d?riv? de page.json, pour typesetter.py jusqu'? l'?tape 5."""
    entries = [
        {"index": r.order + 1, "id": r.id, "ocr": r.ocr,
         "translation": r.fr, "bbox": list(r.text_bbox)}
        for r in page.ordered() if r.status == "ok"
    ]
    atomic_write_text(page_dir / "translations.json",
                      json.dumps(entries, ensure_ascii=False, indent=2) + "\n")


def run(images: list[Path], lang: str, config: PipelineConfig,
        runs_root: Path = ROOT / "output" / "runs") -> Path:
    stems = [p.stem.casefold() for p in images]
    if len(stems) != len(set(stems)):
        raise ValueError("deux pages portent le m?me nom")
    run_id = new_run_id()
    run_dir = runs_root / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    config.save(run_dir)

    for image in images:
        detect_page(image, run_dir / image.stem, run_id=run_id, lang=lang, config=config)

    for stage in (ocr_page, lambda page, _dir: translate_regions(page, config)):
        for image in images:
            page_dir = run_dir / image.stem
            page = load_page(page_dir / "page.json", run_id=run_id, source_path=image)
            stage(page, page_dir)
            save_page(page, page_dir / "page.json")

    for image in images:
        page_dir = run_dir / image.stem
        export_legacy(load_page(page_dir / "page.json", run_id=run_id, source_path=image), page_dir)
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Pipeline Argonaute.")
    parser.add_argument("lang", choices=["ja", "ko", "en", "zh"])
    parser.add_argument("pages", nargs="+", type=Path)
    parser.add_argument("--config", type=Path, help="config.json d'un run pr?c?dent")
    args = parser.parse_args()
    config = PipelineConfig.load(args.config) if args.config else PipelineConfig()
    images = [p.resolve() for p in args.pages]
    print(f"Run termin? -> {run(images, args.lang, config)}")


if __name__ == "__main__":
    main()
