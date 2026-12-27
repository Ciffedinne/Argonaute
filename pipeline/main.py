import sys
from pathlib import Path

from ocr import extract_text
from translator import translate_lines


def translate_bubble(image_path: str | Path, source_lang: str = "ja") -> dict:
    raw_text = extract_text(image_path, source_lang=source_lang)
    if not raw_text:
        return {"source": "", "translation": ""}

    translations = translate_lines([raw_text], source_lang=source_lang)
    translated = translations[0] if translations else ""
    return {"source": raw_text, "translation": translated}


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage : python pipeline/main.py <chemin_image> [ja|ko|en]")
        sys.exit(1)

    img_path = sys.argv[1]
    lang = sys.argv[2].lower() if len(sys.argv) > 2 else "ja"

    result = translate_bubble(img_path, source_lang=lang)
    print(f"\n[{lang.upper()}] OCR  : {result['source']}")
    print(f"[FR] Trad : {result['translation']}\n")
