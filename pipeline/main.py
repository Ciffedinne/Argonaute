import json
import sys
from pathlib import Path

from detector import detect_bubbles
from ocr import extract_text
from translator import translate_lines


def translate_bubble(image_path: str | Path, source_lang: str = "ja") -> dict:
    """OCR + traduction d'une seule bulle déjà découpée."""
    raw_text = extract_text(image_path, source_lang=source_lang)
    translated = translate_lines([raw_text], source_lang=source_lang)[0] if raw_text else ""
    return {
        "image": str(image_path),
        "source_lang": source_lang,
        "ocr": raw_text,
        "translation": translated,
    }


def translate_page(
    page_path: str | Path,
    source_lang: str = "ja",
    output_dir: str | Path = "output/bubbles",
) -> list[dict]:
    """Détecte toutes les bulles d'une page, applique l'OCR et traduit en français."""
    page = Path(page_path)
    bubble_paths = detect_bubbles(page, output_dir=output_dir, source_lang=source_lang)

    results: list[dict] = []
    for idx, b_path in enumerate(bubble_paths, start=1):
        raw_text = extract_text(b_path, source_lang=source_lang)
        translated = translate_lines([raw_text], source_lang=source_lang)[0] if raw_text else ""
        entry = {
            "index": idx,
            "image": str(b_path),
            "ocr": raw_text,
            "translation": translated,
        }
        results.append(entry)
        print(f"\n--- Bulle {idx:02d} ({b_path.name}) ---")
        print(f"[{source_lang.upper()}] OCR  : {raw_text}")
        print(f"[FR] Trad : {translated}")

    page_out_dir = Path(output_dir) / page.stem
    out_json = page_out_dir / "translations.json"
    out_json.write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\nTerminé : {len(results)} bulle(s) traduite(s) -> {out_json}")
    return results


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage page complète : python pipeline/main.py <chemin_page> [ja|ko|en|zh]")
        print("Usage bulle unique  : python pipeline/main.py <chemin_bulle> [ja|ko|en|zh] --single")
        sys.exit(1)

    img_path = sys.argv[1]
    lang = sys.argv[2].lower() if len(sys.argv) > 2 else "ja"
    is_single = "--single" in sys.argv

    if is_single:
        res = translate_bubble(img_path, source_lang=lang)
        print(f"[{lang.upper()}] OCR  : {res['ocr']}")
        print(f"[FR] Trad : {res['translation']}")
    else:
        translate_page(img_path, source_lang=lang)
