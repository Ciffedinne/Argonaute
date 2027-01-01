"""Détection : écrit page.json, mask.png et un crop par région."""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

from config import ROOT, PipelineConfig
from image_io import imread, imwrite
from mask_utils import build_mask, duplicate_ids
from schemas import Page, Region, region_id, save_page, sha256_file

CTD_DIR = ROOT / "vendor" / "comic-text-detector"
_detectors: dict = {}


def _get_detector(config: PipelineConfig):
    key = (config.detector_model, config.detector_input_size)
    if key not in _detectors:
        model = config.resolve(config.detector_model)
        if not model.exists():
            raise FileNotFoundError(f"Modèle introuvable : {model}")
        if str(CTD_DIR) not in sys.path:
            sys.path.insert(0, str(CTD_DIR))
        from inference import TextDetector

        _detectors[key] = TextDetector(
            model_path=str(model), input_size=config.detector_input_size, device="cpu"
        )
    return _detectors[key]


def override_path(overrides_dir: str | Path, stem: str, digest: str) -> Path:
    return Path(overrides_dir) / f"{stem}_{digest[:12]}" / "exclude_mask.png"


def _clamp(value, upper: int) -> int:
    return max(0, min(int(value), upper))  # int() : supprime les types NumPy


def _geometry(blk, width: int, height: int):
    x1, y1, x2, y2 = blk.xyxy
    bbox = (_clamp(x1, width), _clamp(y1, height), _clamp(x2, width), _clamp(y2, height))
    polygons = []
    for line in blk.lines:
        points = np.asarray(line).reshape(-1, 2)
        if len(points) >= 3:
            polygons.append([(_clamp(x, width), _clamp(y, height)) for x, y in points])
    return bbox, polygons


def min_side(width: int, config: PipelineConfig) -> int:
    """Petit côté minimal d'un texte, proportionnel aux petites pages (min_region_size = plafond)."""
    return min(config.min_region_size, max(6, round(width * 0.012)))


def _reading_key(bbox, size: tuple[int, int], rtl: bool, ratio: float):
    width, height = size
    # Bande plafonnée par la largeur : sur un webtoon très haut, l'ordre reste de haut en bas.
    band = max(1, int(min(height, width * 1.5) * ratio))
    center_x = (bbox[0] + bbox[2]) / 2
    return (bbox[1] // band, -center_x if rtl else center_x)


def right_to_left(lang: str, blocks) -> bool:
    """JA : droite à gauche. ZH : seulement si la page est surtout en colonnes. KO/EN : non."""
    if lang == "ja":
        return True
    vertical = sum(bool(getattr(b, "vertical", False)) for b in blocks)
    return lang == "zh" and vertical * 2 > len(blocks)


def detect_page(
    image_path: str | Path,
    page_dir: str | Path,
    *,
    run_id: str,
    lang: str,
    config: PipelineConfig,
    detector=None,
    overrides_dir: str | Path = ROOT / "overrides",
) -> Page:
    source, page_dir = Path(image_path), Path(page_dir)
    img = imread(source)
    height, width = img.shape[:2]
    digest = sha256_file(source)

    detector = detector or _get_detector(config)
    # refine_mode : la valeur par défaut amont est déjà REFINEMASK_INPAINT
    _, mask_refined, blk_list = detector(img, keep_undetected_mask=config.keep_undetected_mask)

    found: dict[str, tuple] = {}
    for blk in blk_list:
        bbox, polygons = _geometry(blk, width, height)
        if min(bbox[2] - bbox[0], bbox[3] - bbox[1]) < min_side(width, config):
            continue
        found[region_id(digest, bbox, polygons)] = (bbox, polygons, blk)

    rtl = right_to_left(lang, [blk for _, _, blk in found.values()])
    ranked = sorted(
        found.items(),
        key=lambda kv: _reading_key(kv[1][0], (width, height), rtl, config.reading_band_ratio),
    )
    regions = [
        Region(
            id=rid,
            order=order,
            text_bbox=bbox,
            line_polygons=polygons,
            vertical=bool(getattr(blk, "vertical", False)),
            font_size=float(getattr(blk, "font_size", -1)),
        )
        for order, (rid, (bbox, polygons, blk)) in enumerate(ranked)
    ]
    page = Page(
        run_id=run_id,
        page_name=source.stem,
        source_sha256=digest,
        lang=lang,
        size=(width, height),
        regions=regions,
    )

    override = override_path(overrides_dir, source.stem, digest)
    exclude = imread(override, cv2.IMREAD_GRAYSCALE) if override.exists() else None
    result = build_mask(mask_refined, regions, (height, width), config, exclude)
    for region in regions:
        if not result.pixels[region.id]:
            region.status = "needs_review"  # rien à effacer : ne pas écrire par-dessus
            region.review = [*region.review, "masque_vide"]
        if region.id in result.cut_ids:
            region.review = [*region.review, "texte_hors_support"]
    duplicates = duplicate_ids(regions, (height, width))
    for region in regions:
        if region.id in duplicates:  # ni traduite ni effacée : sa jumelle s'en charge
            region.status = "skipped"
            region.review = [*region.review, "doublon"]
    page.review_zones = result.review_zones
    imwrite(page_dir / "mask.png", result.mask)
    if exclude is not None:
        imwrite(page_dir / "exclude_mask.png", exclude)  # trace de ce qui a servi
    debug = img.copy()
    for region in regions:
        imwrite(crop_path(page_dir, region.id), crop(img, region.text_bbox, config.crop_pad))
        x1, y1, x2, y2 = region.text_bbox
        cv2.rectangle(debug, (x1, y1), (x2, y2), (0, 200, 0), 2)
        cv2.putText(debug, str(region.order + 1), (x1 + 4, y1 + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
    imwrite(page_dir / "debug_detected.png", debug)
    save_page(page, page_dir / "page.json")
    return page


def crop_path(page_dir: str | Path, rid: str) -> Path:
    return Path(page_dir) / "crops" / f"{rid}.png"


def crop(img: np.ndarray, bbox, pad: int) -> np.ndarray:
    x1, y1, x2, y2 = bbox
    return img[max(0, y1 - pad): y2 + pad, max(0, x1 - pad): x2 + pad]
