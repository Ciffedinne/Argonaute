"""Géométrie générique texte <-> bulle : zone utile et composition ligne par ligne."""
from __future__ import annotations

import re
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import ImageFont

try:  # césure française, facultative
    import pyphen
    _HYPHEN = pyphen.Pyphen(lang="fr_FR", left=3, right=3)
except ImportError:
    _HYPHEN = None

BG_TOLERANCE = 24   # écart maximal au fond, par canal
INSET_RATIO = 0.06  # marge interne, part du petit côté de la zone
GAP_PX = 2          # écart entre deux régions d'une même bulle
LINE_SPACING = 1.15
HYPHEN_GAIN = 1.25  # une césure doit permettre un corps au moins 25 % plus grand


@dataclass
class Layout:
    font: ImageFont.FreeTypeFont
    lines: list[tuple[str, float, float]]  # (texte, centre x, centre y)
    stroke: int
    box: tuple[int, int, int, int]


def _disk(radius: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))


def _distance_to(mask: np.ndarray) -> np.ndarray:
    return cv2.distanceTransform(np.where(mask, 0, 255).astype(np.uint8), cv2.DIST_L2, 5)


def usable_area(cleaned: np.ndarray, support: np.ndarray, others: np.ndarray, zones) -> np.ndarray:
    """Masque booléen des pixels où le français de cette région peut être écrit."""
    height, width = support.shape
    ys, xs = np.nonzero(support)
    if not xs.size:
        return np.zeros_like(support)
    x1, x2, y1, y2 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    background = np.median(cleaned[support], axis=0)
    similar = np.abs(cleaned.astype(np.float32) - background).max(axis=2) <= BG_TOLERANCE

    reach = int(max(x2 - x1, y2 - y1))  # fenêtre de recherche autour du texte
    wx1, wy1 = max(0, x1 - reach), max(0, y1 - reach)
    wx2, wy2 = min(width, x2 + reach), min(height, y2 + reach)
    window = similar[wy1:wy2, wx1:wx2].astype(np.uint8)
    _, labels = cv2.connectedComponents(window, connectivity=4)
    seeds = labels[support[wy1:wy2, wx1:wx2]]
    seeds = seeds[seeds > 0]
    area = np.zeros((height, width), bool)
    closed = False
    if seeds.size:
        part = labels == np.bincount(seeds).argmax()
        # Une composante qui atteint un bord intérieur de la fenêtre n'est pas une bulle fermée.
        closed = not ((wx1 > 0 and part[:, 0].any()) or (wx2 < width and part[:, -1].any())
                      or (wy1 > 0 and part[0].any()) or (wy2 < height and part[-1].any()))
        area[wy1:wy2, wx1:wx2] = part
    if not closed:  # texte libre ou contour ouvert : élargissement prudent, fond semblable seulement
        pad_x = max(8, int((y2 - y1) * 0.35) - int(x2 - x1) // 2)
        limit = np.zeros_like(area)
        limit[max(0, y1 - 8):min(height, y2 + 8), max(0, x1 - pad_x):min(width, x2 + pad_x)] = True
        area &= limit

    ay, ax = np.nonzero(area)
    side = min(ax.max() - ax.min(), ay.max() - ay.min()) if ax.size else 0
    inset = max(2, round(side * INSET_RATIO))
    # Le cadre nul fait aussi respecter la marge au bord de la page.
    framed = np.pad(area.astype(np.uint8), 1)
    area = cv2.distanceTransform(framed, cv2.DIST_L2, 5)[1:-1, 1:-1] > inset

    if others.any():  # bulle partagée : chaque pixel revient à la région la plus proche
        area &= _distance_to(support) + GAP_PX < _distance_to(others)
    for zx1, zy1, zx2, zy2 in zones:
        area[max(0, zy1 - GAP_PX):zy2 + GAP_PX, max(0, zx1 - GAP_PX):zx2 + GAP_PX] = False
    return area


def footprint_area(cleaned: np.ndarray, support: np.ndarray, others: np.ndarray, zones) -> np.ndarray:
    """Repli pour le texte posé sur le dessin : l'emplacement occupé par l'original."""
    height, width = support.shape
    ys, xs = np.nonzero(support)
    if not xs.size:
        return np.zeros_like(support)
    x1, x2, y1, y2 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
    dark = cleaned.max(axis=2) < 96
    wide = x2 - x1  # léger élargissement, davantage pour une colonne étroite ; un trait l'arrête
    reach = round(max(wide * 0.2, min(wide * 0.75, ((y2 - y1) * 0.7 - wide) / 2)))
    left, right = x1, x2
    while left > max(0, x1 - reach) and dark[y1:y2, left - 1].mean() < 0.5:
        left -= 1
    while right < min(width, x2 + reach) and dark[y1:y2, right].mean() < 0.5:
        right += 1
    area = np.zeros_like(support)
    area[y1:y2, left:right] = True
    if others.any():
        area &= _distance_to(support) + GAP_PX < _distance_to(others)
    for zx1, zy1, zx2, zy2 in zones:
        area[max(0, zy1 - GAP_PX):zy2 + GAP_PX, max(0, zx1 - GAP_PX):zx2 + GAP_PX] = False
    return area


def _split(word: str, font, max_width: float) -> tuple[str, str] | None:
    """Plus long début de mot (avec trait d'union) qui tient dans max_width."""
    cuts = [i for i, c in enumerate(word[:-1], 1) if c == "-" and i > 1]
    if _HYPHEN:  # lettres seules : la ponctuation insécable ne compte pas
        for part in re.finditer(r"[^\W\d_]+", word):
            cuts += [part.start() + i for i in _HYPHEN.positions(part.group())]
    for i in sorted(set(cuts), reverse=True):
        head = word[:i] if word[:i].endswith("-") else word[:i] + "-"
        if font.getlength(head) <= max_width:
            return head, word[i:]
    return None


def _run(columns: np.ndarray, cx: int) -> tuple[int, int] | None:
    """Intervalle libre [début, fin[ contenant cx, sinon le plus proche."""
    edges = np.flatnonzero(np.diff(np.concatenate(([0], columns.view(np.int8), [0]))))
    runs = list(zip(edges[::2], edges[1::2]))
    if not runs:
        return None
    return min(runs, key=lambda r: (max(r[0] - cx, cx - r[1] + 1, 0), r[0] - r[1]))


def _axis(area: np.ndarray) -> tuple[int, int]:
    """Centre du corps de la zone : la queue d'une bulle ne décale pas le texte."""
    framed = np.pad(area.astype(np.uint8), 1)
    depth = cv2.distanceTransform(framed, cv2.DIST_L2, 5)[1:-1, 1:-1]
    core = (depth >= 0.4 * depth.max()) & area
    _, labels, stats, centres = cv2.connectedComponentsWithStats(core.astype(np.uint8))
    x, y = centres[1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])]
    return round(float(x)), round(float(y))


def _compose(words, font, area, cx, top, count, line_height, stroke, hyphenate,
             centred=False, limit=None):
    pending, lines = list(words), []
    for index in range(count):
        y = top + index * line_height
        if y < 0 or y + line_height > area.shape[0]:
            return None
        run = _run(area[y:y + line_height].all(axis=0), cx)
        if run is None:
            return None
        if centred:  # toutes les lignes sur le même axe
            x = cx
            room = 2 * min(cx - run[0], run[1] - cx) - 2 * stroke
        else:
            x = (run[0] + run[1]) / 2
            room = run[1] - run[0] - 2 * stroke
        if limit:
            room = min(room, limit)
        text = ""
        while pending:
            candidate = f"{text} {pending[0]}" if text else pending[0]
            if font.getlength(candidate) <= room:
                text = candidate
                pending.pop(0)
                continue
            if hyphenate:
                prefix = f"{text} " if text else ""
                cut = _split(pending[0], font, room - font.getlength(prefix))
                if cut:
                    text, pending[0] = prefix + cut[0], cut[1]
            break
        if not text:
            return None
        lines.append((text, x, y + line_height / 2))
        if not pending:
            return lines if index == count - 1 else None
    return None


def _balance(lines, words, font, area, cx, top, line_height, stroke, hyphenate, centred):
    """Même nombre de lignes, longueurs plus régulières, sans césure supplémentaire."""
    if len(lines) < 2:
        return lines
    widest = max(font.getlength(t) for t, _, _ in lines)
    cuts = sum(t.endswith("-") for t, _, _ in lines)
    for factor in (0.6, 0.7, 0.8, 0.9):
        other = _compose(words, font, area, cx, top, len(lines), line_height, stroke,
                         hyphenate, centred, widest * factor)
        if other and sum(t.endswith("-") for t, _, _ in other) <= cuts:
            return other
    return lines


def fit_area(text: str, area: np.ndarray, font_path, min_size: int, max_size: int,
             stroke_ratio: float, halo: bool = False,
             floor: int = 8) -> Layout | None:
    ys, _ = np.nonzero(area)
    words = [w for w in text.split(" ") if w]  # conserve les espaces insécables
    if not ys.size or not words:
        return None
    cx, cy = _axis(area)
    floor = min(floor, min_size)

    def largest(high: int, low: int, hyphenate: bool, centred: bool) -> Layout | None:
        for size in range(high, low - 1, -1):
            font = ImageFont.truetype(str(font_path), size)
            if halo:  # liseré toujours présent ; ceux de deux lignes peuvent se toucher
                stroke = max(1, round(size * stroke_ratio))
                line_height = round(size * LINE_SPACING) + stroke
            else:
                stroke = 0 if size <= 9 else round(size * stroke_ratio)
                line_height = round(size * LINE_SPACING) + 2 * stroke
            most = (ys.max() - ys.min() + 1) // line_height
            for count in range(1, most + 1):
                middle = cy - count * line_height // 2
                for shift in (0, -line_height // 4, line_height // 4,
                              -line_height // 2, line_height // 2):
                    top = middle + shift
                    lines = _compose(words, font, area, cx, top, count,
                                     line_height, stroke, hyphenate, centred)
                    if lines:
                        lines = _balance(lines, words, font, area, cx, top, line_height,
                                         stroke, hyphenate, centred)
                        spans = [(x - font.getlength(t) / 2, x + font.getlength(t) / 2)
                                 for t, x, _ in lines]
                        box = (int(min(a for a, _ in spans)) - stroke,
                               int(lines[0][2] - line_height / 2),
                               int(np.ceil(max(b for _, b in spans))) + stroke,
                               int(lines[-1][2] + line_height / 2))
                        return Layout(font, lines, stroke, box)
        return None

    def aligned(high: int, low: int, hyphenate: bool) -> Layout | None:
        """Préfère l'axe commun, sauf s'il coûte plus de 10 % de corps."""
        centred = largest(high, low, hyphenate, True)
        if centred:
            low = int(centred.font.size / 0.9) + 1
        return largest(high, low, hyphenate, False) or centred

    for high, low in ((max_size, min_size), (min_size - 1, floor)):
        plain = aligned(high, low, False)
        broken = aligned(high, low, True)
        if plain and (not broken or broken.font.size < plain.font.size * HYPHEN_GAIN):
            return plain
        if broken:
            return broken
    return None
