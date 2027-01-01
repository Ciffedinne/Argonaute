"""Masque de texte contraint par les polygones de lignes du détecteur."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from config import PipelineConfig
from schemas import Box, Region


@dataclass
class MaskResult:
    mask: np.ndarray                  # 0/255, jamais hors support
    pixels: dict[str, int]            # pixels retenus par région
    cut_ids: set[str]                 # régions dont le masque détecteur déborde
    review_zones: list[Box]           # détections hors de tout support


def _ellipse(radius: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))


def region_support(region: Region, shape_hw: tuple[int, int], ratio: float) -> np.ndarray:
    """Vrais polygones de lignes, dilatés selon la hauteur de chaque ligne."""
    support = np.zeros(shape_hw, np.uint8)
    x1, y1, x2, y2 = region.text_bbox
    polygons = region.line_polygons or [[(x1, y1), (x2, y1), (x2, y2), (x1, y2)]]
    for polygon in polygons:
        points = np.array(polygon, np.int32)
        line_height = min(cv2.minAreaRect(points)[1])  # largeur d'une colonne verticale
        layer = np.zeros(shape_hw, np.uint8)
        cv2.fillPoly(layer, [points], 255)
        support |= cv2.dilate(layer, _ellipse(max(2, round(line_height * ratio))))
    return support


def supports_union(regions: list[Region], shape_hw: tuple[int, int], ratio: float) -> np.ndarray:
    union = np.zeros(shape_hw, np.uint8)
    for region in regions:
        union |= region_support(region, shape_hw, ratio)
    return union


def _binarize(mask: np.ndarray, shape_hw: tuple[int, int], threshold: int) -> np.ndarray:
    if mask.shape[:2] != shape_hw:
        mask = cv2.resize(mask, (shape_hw[1], shape_hw[0]), interpolation=cv2.INTER_NEAREST)
    return np.where(mask > threshold, 255, 0).astype(np.uint8)


def build_mask(
    detector_mask: np.ndarray,
    regions: list[Region],
    shape_hw: tuple[int, int],
    config: PipelineConfig,
    exclude_mask: np.ndarray | None = None,
) -> MaskResult:
    """masque = détecteur ∩ support, dilaté sans sortir du support, moins l'exclusion."""
    raw = _binarize(detector_mask, shape_hw, config.mask_threshold)
    protect = np.zeros(shape_hw, bool)
    if exclude_mask is not None:
        if exclude_mask.shape[:2] != shape_hw:
            raise ValueError(f"exclude_mask {exclude_mask.shape[:2]} différent de la page {shape_hw}")
        protect = exclude_mask > 127  # blanc = ne pas effacer

    supports = {r.id: region_support(r, shape_hw, config.support_dilate_ratio) for r in regions}
    union = np.zeros(shape_hw, np.uint8)
    final = np.zeros(shape_hw, np.uint8)
    for support in supports.values():
        union |= support
        inside = raw & support
        if config.mask_dilate_px:
            inside = cv2.dilate(inside, _ellipse(config.mask_dilate_px)) & support
        final |= inside
    final[protect] = 0

    outside = raw & ~union
    outside[protect] = 0
    count, labels, stats, _ = cv2.connectedComponentsWithStats(outside, connectivity=8)
    big = [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= config.review_min_area]
    zones = [
        (int(x), int(y), int(x + w), int(y + h))
        for x, y, w, h in (stats[i, :4] for i in big)
    ]
    big_pixels = np.isin(labels, big)
    cut = {
        rid for rid, support in supports.items()
        if np.any(big_pixels & (cv2.dilate(support, _ellipse(3)) > 0))
    }
    pixels = {rid: int(np.count_nonzero(final & support)) for rid, support in supports.items()}
    return MaskResult(final, pixels, cut, zones)


def find_residue(
    detector_mask: np.ndarray,
    regions: list[Region],
    config: PipelineConfig,
    protect: np.ndarray | None = None,
) -> set[str]:
    """Régions effacées où le détecteur voit encore du texte sur l'image nettoyée."""
    shape_hw = detector_mask.shape[:2]
    raw = _binarize(detector_mask, shape_hw, config.mask_threshold)
    if protect is not None:
        raw[protect > 127] = 0
    found = set()
    for region in regions:
        inside = raw & region_support(region, shape_hw, config.support_dilate_ratio)
        stats = cv2.connectedComponentsWithStats(inside, connectivity=8)[2]
        if np.any(stats[1:, cv2.CC_STAT_AREA] >= config.review_min_area):
            found.add(region.id)
    return found


def duplicate_ids(regions: list[Region], shape_hw: tuple[int, int]) -> set[str]:
    """Régions redondantes : copies, blocs recouvrant plusieurs bulles, fragments inclus."""
    def box(r):
        layer = np.zeros(shape_hw, bool)
        x1, y1, x2, y2 = r.text_bbox
        layer[y1:y2, x1:x2] = True
        return layer

    boxes = {r.id: box(r) for r in sorted(regions, key=lambda r: r.order)}
    area = {rid: max(1, int(b.sum())) for rid, b in boxes.items()}

    def covered(a, b):  # part de a située dans b
        return np.count_nonzero(boxes[a] & boxes[b]) / area[a]

    dropped: set[str] = set()
    ids = list(boxes)
    for i, a in enumerate(ids):  # copies quasi identiques
        for b in ids[i + 1:]:
            if a not in dropped and covered(a, b) >= 0.8 and covered(b, a) >= 0.8:
                dropped.add(b)
    for a in sorted(ids, key=area.get, reverse=True):  # bloc qui fusionne plusieurs textes
        parts: list[str] = []
        for b in ids:
            if (b != a and b not in dropped and area[b] < area[a] and covered(b, a) >= 0.8
                    and all(covered(b, p) < 0.2 for p in parts)):
                parts.append(b)
        if a not in dropped and len(parts) >= 2:
            union = np.any([boxes[p] for p in parts], axis=0)
            if np.count_nonzero(union & boxes[a]) >= 0.4 * area[a]:
                dropped.add(a)
    for a in ids:  # fragment d'un texte plus grand
        if any(b != a and b not in dropped and area[a] < area[b] and covered(a, b) >= 0.8 for b in ids):
            dropped.add(a)
    return dropped


def leftover_ink(img: np.ndarray, regions: list[Region], shape_hw: tuple[int, int], ratio: float) -> np.ndarray:
    """Encre oubliée par le détecteur (points, tirets, furigana) autour d'un texte sur fond clair ou sombre.

    Seules les petites taches entièrement contenues près du texte sont prises : un contour de
    bulle ou un trait du dessin traverse la fenêtre ou dépasse la taille d'un caractère.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.int16)
    found = np.zeros(shape_hw, np.uint8)
    for region in regions:
        x1, y1, x2, y2 = region.text_bbox
        polygons = region.line_polygons or [[(x1, y1), (x2, y1), (x2, y2), (x1, y2)]]
        glyph = float(np.median([min(cv2.minAreaRect(np.array(p, np.int32))[1]) for p in polygons]))
        glyph = max(6.0, min(glyph, shape_hw[1] * 0.035))  # un gros titre n’élargit pas la recherche
        pad = round(glyph * 0.9)
        wx1, wy1 = max(0, x1 - pad), max(0, y1 - pad)
        wx2, wy2 = min(shape_hw[1], x2 + pad), min(shape_hw[0], y2 + pad)
        window = gray[wy1:wy2, wx1:wx2]
        background = float(np.median(window))
        # Fond uni clair ou sombre uniquement : sur une trame ou un dessin, on ne touche à rien.
        if 80 < background < 175 or (np.abs(window - background) <= 30).mean() < 0.55:
            continue
        ink = (np.abs(window - background) > 40).astype(np.uint8)
        near = region_support(region, shape_hw, ratio)[wy1:wy2, wx1:wx2]
        near = cv2.dilate(near, _ellipse(max(1, pad // 2)))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
        height, width = window.shape
        for i in range(1, count):
            x, y, w, h = stats[i, :4]
            inside = x > 0 and y > 0 and x + w < width and y + h < height
            if inside and max(w, h) <= 1.8 * glyph and np.any(near[labels == i]):
                found[wy1:wy2, wx1:wx2][labels == i] = 255
    return cv2.dilate(found, _ellipse(1))
