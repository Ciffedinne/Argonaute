from pathlib import Path
import cv2
import numpy as np


def _textline_support_mask(shape_hw: tuple[int, int], blk_list: list | None, pad: int = 6) -> np.ndarray:
    h, w = shape_hw
    support = np.zeros((h, w), dtype=np.uint8)
    if not blk_list:
        return support

    for blk in blk_list:
        lines = getattr(blk, "lines", None)
        if lines:
            for poly in lines:
                pts = np.asarray(poly, dtype=np.int32).reshape(-1, 2)
                if pts.shape[0] >= 3:
                    x1, y1 = pts.min(axis=0)
                    x2, y2 = pts.max(axis=0)
                    cv2.rectangle(
                        support,
                        (max(0, int(x1) - pad), max(0, int(y1) - pad)),
                        (min(w - 1, int(x2) + pad), min(h - 1, int(y2) + pad)),
                        255,
                        -1,
                    )
        else:
            x1, y1, x2, y2 = [int(v) for v in blk.xyxy]
            cv2.rectangle(
                support,
                (max(0, x1 - pad), max(0, y1 - pad)),
                (min(w - 1, x2 + pad), min(h - 1, y2 + pad)),
                255,
                -1,
            )
    return support


def harden_mask(
    mask_refined: np.ndarray | None,
    img_bgr: np.ndarray,
    blk_list: list | None = None,
    exclude_mask: np.ndarray | None = None,
    close_px: int = 5,
    expand_px: int = 3,
    min_area: int = 16,
) -> np.ndarray:
    """Durcissement générique de mask.png (sans règles codées en dur par page)."""
    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    mask = np.zeros((h, w), dtype=np.uint8)
    if mask_refined is not None:
        m = (
            mask_refined
            if mask_refined.shape[:2] == (h, w)
            else cv2.resize(mask_refined, (w, h), interpolation=cv2.INTER_NEAREST)
        )
        mask = (m > 40).astype(np.uint8) * 255

    support = _textline_support_mask((h, w), blk_list, pad=6)
    has_support = bool(np.any(support > 0))

    # 1. Filtrage AVANT fermeture pour éviter de souder un décor à une bulle
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    pre_clean = np.zeros((h, w), dtype=np.uint8)

    for label_id in range(1, num_labels):
        _, _, bw, bh, area = stats[label_id]
        if area < min_area:
            continue

        comp = labels == label_id
        comp_u8 = comp.astype(np.uint8) * 255

        # Rejette les composantes très compactes/épaisses hors support texte (ex. motifs/nœuds)
        extent = area / float(max(1, bw * bh))
        if has_support:
            overlap = float(np.count_nonzero(comp & (support > 0))) / float(area)
            if overlap < 0.20 and extent > 0.55:
                continue

        vals = gray[comp]
        # Garde si contraste franc (texte sombre ou blanc sur bandeau)
        has_dark = float(np.mean(vals < 150)) >= 0.08
        has_bright = float(np.mean(vals > 215)) >= 0.35
        if not (has_dark or has_bright):
            continue

        pre_clean[comp] = 255

    # 2. Fermeture légère pour relier les caractères d'une même ligne
    if close_px > 1 and np.any(pre_clean > 0):
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_px, close_px))
        pre_clean = cv2.morphologyEx(pre_clean, cv2.MORPH_CLOSE, k_close, iterations=1)

    # 3. Contour élargi contrôlé autour des zones retenues
    if expand_px > 0 and np.any(pre_clean > 0):
        k_exp = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (expand_px * 2 + 1, expand_px * 2 + 1))
        pre_clean = cv2.dilate(pre_clean, k_exp, iterations=1)

    # 4. Masque d'exclusion manuel optionnel (debug uniquement, jamais obligatoire)
    if exclude_mask is not None:
        ex = (
            exclude_mask
            if exclude_mask.shape[:2] == (h, w)
            else cv2.resize(exclude_mask, (w, h), interpolation=cv2.INTER_NEAREST)
        )
        pre_clean[ex > 0] = 0

    return pre_clean
