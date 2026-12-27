import json
import sys
from pathlib import Path

from detector import detect_bubbles
from ocr import extract_text
from translator import translate_single


def _deduplicate_ocr_texts(raw_texts: list[str]) -> list[str]:
    """Supprime les colonnes de texte dupliquées entre bulles adjacentes.
    En cas de doublon (>= 2 caractères), le segment est conservé dans la bulle
    la plus longue et retiré de la bulle voisine où il déborde.
    """
    segments_list = [t.split() for t in raw_texts]

    for i in range(len(segments_list) - 1):
        curr_segs = segments_list[i]
        next_segs = segments_list[i + 1]
        if not curr_segs or not next_segs:
            continue

        curr_len = len("".join(curr_segs))
        next_len = len("".join(next_segs))

        # Doublons communs entre deux bulles voisines
        common = {s for s in curr_segs if len(s) >= 2 and s in next_segs}
        if not common:
            continue

        if curr_len <= next_len:
            segments_list[i] = [s for s in curr_segs if s not in common]
        else:
            segments_list[i + 1] = [s for s in next_segs if s not in common]

    return [" ".join(segs).strip() for segs in segments_list]


def translate_bubble(image_path: str | Path, source_lang: str = "ja") -> dict:
    raw_text = extract_text(image_path, source_lang=source_lang)
    translated = translate_single(raw_text, source_lang=source_lang) if raw_text else ""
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
    page = Path(page_path)
    bubble_paths = detect_bubbles(page, output_dir=output_dir, source_lang=source_lang)

    # 1. Extraction OCR + déduplication inter-bulles
    raw_texts = [extract_text(b_path, source_lang=source_lang) for b_path in bubble_paths]
    raw_texts = _deduplicate_ocr_texts(raw_texts)

    # 2. Traduction bulle par bulle avec le contexte nettoyé
    results: list[dict] = []
    for idx, (b_path, raw_text) in enumerate(zip(bubble_paths, raw_texts), start=1):
        context = [t for i, t in enumerate(raw_texts) if i != (idx - 1) and t.strip()]
        translated = (
            translate_single(raw_text, source_lang=source_lang, context=context)
            if raw_text
            else ""
        )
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
