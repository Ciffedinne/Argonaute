import sys
from pathlib import Path

import cv2
import numpy as np

CTD_DIR = Path(__file__).resolve().parent.parent / "vendor" / "comic-text-detector"
MODEL_PATH = CTD_DIR / "data" / "comictextdetector.pt.onnx"

if str(CTD_DIR) not in sys.path:
    sys.path.insert(0, str(CTD_DIR))

from inference import TextDetector
from utils.textmask import REFINEMASK_INPAINT
from mask_utils import harden_mask

_detector = None


def _get_detector() -> TextDetector:
    global _detector
    if _detector is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Modèle introuvable : {MODEL_PATH}")
        _detector = TextDetector(
            model_path=str(MODEL_PATH),
            input_size=1024,
            device="cpu",
        )
    return _detector


def _imread_unicode(path: Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Impossible de lire l'image : {path}")
    return img


def _imwrite_unicode(path: Path, img: np.ndarray) -> None:
    ext = path.suffix or ".png"
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        raise IOError(f"Impossible d'encoder l'image : {path}")
    buf.tofile(str(path))


def _sort_boxes(
    boxes: list[tuple[int, int, int, int]],
    img_h: int,
    source_lang: str,
) -> list[tuple[int, int, int, int]]:
    """Trie les blocs selon le sens de lecture (RTL pour ja/zh, LTR pour ko/en)."""
    if not boxes:
        return []
    band_h = max(1, int(img_h * 0.22))
    if source_lang in ("ja", "zh"):
        # Bandes de haut en bas, puis droite -> gauche
        return sorted(boxes, key=lambda b: (b[1] // band_h, -((b[0] + b[2]) / 2)))
    # Bandes de haut en bas, puis gauche -> droite
    return sorted(boxes, key=lambda b: (b[1] // band_h, (b[0] + b[2]) / 2))


def detect_bubbles(
    image_path: str | Path,
    output_dir: str | Path = "output/bubbles",
    source_lang: str = "ja",
    pad: int = 4,
    min_size: int = 12,
) -> list[Path]:
    """Détecte les zones de texte via comic-text-detector et sauvegarde les découpes + masque."""
    page_path = Path(image_path)
    img = _imread_unicode(page_path)
    img_h, img_w = img.shape[:2]

    detector = _get_detector()
    _, mask_refined, blk_list = detector(
        img,
        refine_mode=REFINEMASK_INPAINT,
        keep_undetected_mask=True,
    )

    page_out_dir = Path(output_dir) / page_path.stem
    page_out_dir.mkdir(parents=True, exist_ok=True)

    # Nettoie les anciennes découpes pour éviter les résidus d'un run précédent
    for old_file in page_out_dir.glob("bubble_*.png"):
        old_file.unlink()

    # Sauvegarde du masque de texte solidifi? (utile pour l'in-painting)
    exclude_path = page_out_dir / "exclude_mask.png"
    exclude_mask = cv2.imread(str(exclude_path), cv2.IMREAD_GRAYSCALE) if exclude_path.exists() else None
    hardened_mask = harden_mask(mask_refined, img, blk_list=blk_list, exclude_mask=exclude_mask)
    _imwrite_unicode(page_out_dir / "mask.png", hardened_mask)

    raw_boxes: list[tuple[int, int, int, int]] = []
    for blk in blk_list:
        x1, y1, x2, y2 = [int(v) for v in blk.xyxy]
        x1 = max(0, x1 - pad)
        y1 = max(0, y1 - pad)
        x2 = min(img_w, x2 + pad)
        y2 = min(img_h, y2 + pad)
        if (x2 - x1) >= min_size and (y2 - y1) >= min_size:
            raw_boxes.append((x1, y1, x2, y2))

    sorted_boxes = _sort_boxes(raw_boxes, img_h=img_h, source_lang=source_lang)

    debug_img = img.copy()
    bubble_paths: list[Path] = []
    for idx, (x1, y1, x2, y2) in enumerate(sorted_boxes, start=1):
        crop = img[y1:y2, x1:x2]
        out_path = page_out_dir / f"bubble_{idx:02d}.png"
        _imwrite_unicode(out_path, crop)
        bubble_paths.append(out_path)

        cv2.rectangle(debug_img, (x1, y1), (x2, y2), (0, 200, 0), 2)
        cv2.putText(
            debug_img,
            str(idx),
            (x1 + 4, min(img_h - 6, y1 + 22)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )

    _imwrite_unicode(page_out_dir / "debug_detected.png", debug_img)
    print(f"Détecté {len(bubble_paths)} zone(s) -> {page_out_dir}")
    return bubble_paths


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage : python pipeline/detector.py <chemin_page> [ja|ko|en|zh]")
        sys.exit(1)

    img_arg = sys.argv[1]
    lang_arg = sys.argv[2].lower() if len(sys.argv) > 2 else "ja"
    detect_bubbles(img_arg, source_lang=lang_arg)


def detect_bubbles_with_boxes(
    image_path: str | Path,
    output_dir: str | Path = "output/bubbles",
    source_lang: str = "ja",
) -> list[tuple[Path, list[int] | None]]:
    """Retourne [(bubble_path, [x1, y1, x2, y2]), ...] en s'appuyant sur detect_bubbles + blk_list/mask."""
    page = Path(image_path)
    bubble_paths = detect_bubbles(page, output_dir=output_dir, source_lang=source_lang)
    page_out_dir = Path(output_dir) / page.stem
    mask_path = page_out_dir / "mask.png"

    boxes: list[list[int]] = []
    if mask_path.exists():
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is not None and np.any(mask > 0):
            num_labels, _, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), connectivity=8)
            comps = []
            for lbl in range(1, num_labels):
                x, y, bw, bh, area = [int(v) for v in stats[lbl]]
                if area >= 120:
                    pad_x = max(8, int(bw * 0.15))
                    pad_y = max(8, int(bh * 0.15))
                    comps.append([max(0, int(x - pad_x)), max(0, int(y - pad_y)), int(x + bw + pad_x), int(y + bh + pad_y)])
            # Tri approximatif manga (haut -> bas, puis droite -> gauche par bande)
            comps.sort(key=lambda b: (b[1] // 140, -b[0]))
            boxes = comps

    items: list[tuple[Path, list[int] | None]] = []
    for i, bp in enumerate(bubble_paths):
        bbox = boxes[i] if i < len(boxes) else None
        items.append((bp, bbox))
    return items
