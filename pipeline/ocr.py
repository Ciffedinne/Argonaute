import os
from pathlib import Path

# Mode hors ligne + contournement du bug oneDNN/PIR sous Windows CPU
os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"
os.environ["FLAGS_use_mkldnn"] = "0"

_manga_ocr = None
_paddle_ocrs: dict = {}


def _get_manga_ocr():
    global _manga_ocr
    if _manga_ocr is None:
        from manga_ocr import MangaOcr
        _manga_ocr = MangaOcr()
    return _manga_ocr


def _get_paddle_ocr(lang: str):
    if lang not in _paddle_ocrs:
        from paddleocr import PaddleOCR
        # Mapping vers les codes langues de PaddleOCR
        paddle_lang_map = {
            "ko": "korean",
            "en": "en",
            "zh": "ch",
        }
        paddle_lang = paddle_lang_map[lang]
        _paddle_ocrs[lang] = PaddleOCR(
            use_textline_orientation=True,
            lang=paddle_lang,
            enable_mkldnn=False,
        )
    return _paddle_ocrs[lang]


def extract_text(image_path: str | Path, source_lang: str = "ja") -> str:
    """Extrait le texte d'une image de bulle découpée (JA / KO / EN / ZH)."""
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image introuvable : {path}")

    if source_lang == "ja":
        ocr = _get_manga_ocr()
        return ocr(str(path)).strip()

    if source_lang in ("ko", "en", "zh"):
        ocr = _get_paddle_ocr(source_lang)
        lines: list[str] = []

        # API PaddleOCR 3.x (predict)
        if hasattr(ocr, "predict"):
            results = ocr.predict(str(path))
            for res in results:
                texts = res.get("rec_texts", []) if isinstance(res, dict) else getattr(res, "rec_texts", [])
                for text in texts:
                    if text:
                        lines.append(str(text).strip())
        else:
            # Fallback PaddleOCR 2.x
            result = ocr.ocr(str(path), cls=True)
            if result and result[0]:
                for item in result[0]:
                    text = item[1][0]
                    if text:
                        lines.append(text.strip())

        return " ".join(lines).strip()

    raise ValueError(f"Langue non prise en charge : {source_lang}")


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage : python pipeline/ocr.py <chemin_image> [ja|ko|en|zh]")
        sys.exit(1)

    img = sys.argv[1]
    lang = sys.argv[2] if len(sys.argv) > 2 else "ja"
    print(f"[{lang.upper()}] -> {extract_text(img, source_lang=lang)}")
