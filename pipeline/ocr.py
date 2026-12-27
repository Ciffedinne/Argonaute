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
        paddle_lang_map = {
            "ko": "korean",
            "en": "en",
            "zh": "ch",
        }
        paddle_lang = paddle_lang_map[lang]
        _paddle_ocrs[lang] = PaddleOCR(
            use_doc_orientation_classify=False, use_doc_unwarping=False, use_textline_orientation=False,
            lang=paddle_lang,
            enable_mkldnn=False,
        )
    return _paddle_ocrs[lang]


def _box_metrics(box) -> tuple[float, float, float, float] | None:
    """Retourne (x_center, y_center, width, height) depuis [x1,y1,x2,y2] ou un polygone."""
    try:
        # Format [x1, y1, x2, y2]
        if len(box) == 4 and not hasattr(box[0], "__len__"):
            x1, y1, x2, y2 = [float(v) for v in box]
        else:
            # Format polygone [[x,y], [x,y], ...]
            xs = [float(pt[0]) for pt in box]
            ys = [float(pt[1]) for pt in box]
            x1, x2 = min(xs), max(xs)
            y1, y2 = min(ys), max(ys)
        return (x1 + x2) / 2.0, (y1 + y2) / 2.0, max(1.0, x2 - x1), max(1.0, y2 - y1)
    except Exception:
        return None


def _sort_ocr_items(items: list[tuple[str, tuple[float, float, float, float]]], source_lang: str) -> list[str]:
    """Trie les blocs OCR selon le sens de lecture de la bulle."""
    if not items:
        return []

    vertical_count = sum(1 for _, (_, _, w, h) in items if h > w * 1.2)
    is_vertical = source_lang == "zh" and vertical_count >= max(1, len(items) / 2)

    if is_vertical:
        # Manga/manhua vertical : colonnes de droite à gauche, puis haut en bas
        sorted_items = sorted(items, key=lambda it: (-it[1][0], it[1][1]))
    else:
        # Horizontal standard : haut en bas, puis gauche à droite
        sorted_items = sorted(items, key=lambda it: (it[1][1], it[1][0]))

    return [text for text, _ in sorted_items]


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
        items: list[tuple[str, tuple[float, float, float, float]]] = []
        raw_texts: list[str] = []

        # API PaddleOCR 3.x (predict)
        if hasattr(ocr, "predict"):
            results = ocr.predict(str(path))
            for res in results:
                if isinstance(res, dict):
                    texts = res.get("rec_texts", [])
                    boxes = res.get("rec_boxes", None)
                    if boxes is None or len(boxes) == 0:
                        boxes = res.get("rec_polys", res.get("dt_polys", []))
                else:
                    texts = getattr(res, "rec_texts", [])
                    boxes = getattr(res, "rec_boxes", None)
                    if boxes is None or len(boxes) == 0:
                        boxes = getattr(res, "rec_polys", getattr(res, "dt_polys", []))

                for i, text in enumerate(texts):
                    t = str(text).strip() if text else ""
                    if not t:
                        continue
                    raw_texts.append(t)
                    if boxes is not None and i < len(boxes):
                        metrics = _box_metrics(boxes[i])
                        if metrics is not None:
                            items.append((t, metrics))
        else:
            # Fallback PaddleOCR 2.x
            result = ocr.ocr(str(path), cls=True)
            if result and result[0]:
                for entry in result[0]:
                    poly, rec = entry[0], entry[1]
                    t = str(rec[0]).strip() if rec and rec[0] else ""
                    if not t:
                        continue
                    raw_texts.append(t)
                    metrics = _box_metrics(poly)
                    if metrics is not None:
                        items.append((t, metrics))

        if len(items) == len(raw_texts) and items:
            ordered = _sort_ocr_items(items, source_lang=source_lang)
            return " ".join(ordered).strip()
        return " ".join(raw_texts).strip()

    raise ValueError(f"Langue non prise en charge : {source_lang}")


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage : python pipeline/ocr.py <chemin_image> [ja|ko|en|zh]")
        sys.exit(1)

    img = sys.argv[1]
    lang = sys.argv[2] if len(sys.argv) > 2 else "ja"
    print(f"[{lang.upper()}] -> {extract_text(img, source_lang=lang)}")

