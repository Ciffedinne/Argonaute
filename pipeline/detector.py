from pathlib import Path
from PIL import Image, ImageDraw
from huggingface_hub import hf_hub_download
from ultralytics import YOLO

HF_REPO_ID = "ogkalu/comic-speech-bubble-detector-yolov8m"
HF_FILENAME = "comic-speech-bubble-detector.pt"

_yolo_model = None


def _get_model() -> YOLO:
    global _yolo_model
    if _yolo_model is None:
        model_path = hf_hub_download(repo_id=HF_REPO_ID, filename=HF_FILENAME)
        _yolo_model = YOLO(model_path)
    return _yolo_model


def _filter_nested_boxes(
    boxes: list[tuple[int, int, int, int]], overlap_ratio: float = 0.7
) -> list[tuple[int, int, int, int]]:
    """Supprime les petites boîtes majoritairement incluses dans une plus grande."""
    boxes_sorted = sorted(boxes, key=lambda b: b[2] * b[3], reverse=True)
    kept: list[tuple[int, int, int, int]] = []

    for box in boxes_sorted:
        bx, by, bw, bh = box
        b_area = float(bw * bh)
        is_nested = False

        for kx, ky, kw, kh in kept:
            ix1 = max(bx, kx)
            iy1 = max(by, ky)
            ix2 = min(bx + bw, kx + kw)
            iy2 = min(by + bh, ky + kh)
            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            if b_area > 0 and (inter / b_area) >= overlap_ratio:
                is_nested = True
                break

        if not is_nested:
            kept.append(box)

    return kept


def _sort_reading_order(
    boxes: list[tuple[int, int, int, int]], source_lang: str
) -> list[tuple[int, int, int, int]]:
    """Trie les bulles dans l'ordre de lecture.
    - Japonais (ja) et chinois style manga (zh) : haut -> bas, droite -> gauche.
    - Anglais (en) et coréen (ko) : haut -> bas, gauche -> droite.
    """
    row_threshold = 100
    boxes_sorted_y = sorted(boxes, key=lambda b: b[1])
    rows: list[list[tuple[int, int, int, int]]] = []

    for box in boxes_sorted_y:
        if not rows or abs(box[1] - rows[-1][0][1]) > row_threshold:
            rows.append([box])
        else:
            rows[-1].append(box)

    reverse_x = source_lang in ("ja", "zh")
    ordered: list[tuple[int, int, int, int]] = []
    for row in rows:
        ordered.extend(sorted(row, key=lambda b: b[0], reverse=reverse_x))
    return ordered


def detect_bubbles(
    image_path: str | Path,
    output_dir: str | Path = "output/bubbles",
    source_lang: str = "ja",
    conf: float = 0.35,
    save_debug: bool = True,
) -> list[Path]:
    """Détecte et découpe les bulles d'une page avec YOLOv8 (sans OpenCV).
    Chaque page a son propre sous-dossier nommé d'après le fichier image.
    """
    img_path = Path(image_path)
    if not img_path.exists():
        raise FileNotFoundError(f"Image introuvable : {img_path}")

    img = Image.open(img_path).convert("RGB")
    w_img, h_img = img.size

    model = _get_model()
    results = model.predict(source=img, conf=conf, verbose=False)

    boxes: list[tuple[int, int, int, int]] = []
    if results and results[0].boxes is not None:
        for xyxy in results[0].boxes.xyxy.cpu().tolist():
            x1, y1, x2, y2 = [int(v) for v in xyxy]
            w = x2 - x1
            h = y2 - y1
            if w > 10 and h > 10:
                boxes.append((x1, y1, w, h))

    boxes = _filter_nested_boxes(boxes, overlap_ratio=0.35)
    boxes = _sort_reading_order(boxes, source_lang=source_lang)

    out_path = Path(output_dir) / img_path.stem
    out_path.mkdir(parents=True, exist_ok=True)
    for old in out_path.glob("bubble_*.png"):
        old.unlink()

    saved_paths: list[Path] = []
    debug_img = img.copy() if save_debug else None
    draw = ImageDraw.Draw(debug_img) if debug_img is not None else None

    pad = 2
    for idx, (x, y, w, h) in enumerate(boxes, start=1):
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(w_img, x + w + pad)
        y2 = min(h_img, y + h + pad)

        crop = img.crop((x1, y1, x2, y2))
        bubble_file = out_path / f"bubble_{idx:02d}.png"
        crop.save(bubble_file)
        saved_paths.append(bubble_file)

        if draw is not None:
            draw.rectangle([x1, y1, x2, y2], outline=(0, 200, 0), width=3)
            draw.text((x1 + 6, y1 + 4), str(idx), fill=(255, 0, 0))

    if save_debug and debug_img is not None:
        debug_file = out_path / "debug_detected.png"
        debug_img.save(debug_file)

    return saved_paths


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage : python pipeline/detector.py <chemin_page> [ja|ko|en|zh]")
        sys.exit(1)

    page = sys.argv[1]
    lang = sys.argv[2].lower() if len(sys.argv) > 2 else "ja"
    bubbles = detect_bubbles(page, source_lang=lang)
    page_dir = Path("output/bubbles") / Path(page).stem
    print(f"{len(bubbles)} bulle(s) détectée(s) dans {page}")
    for b in bubbles:
        print(f" - {b}")
    print(f"Aperçu annoté : {page_dir / 'debug_detected.png'}")



