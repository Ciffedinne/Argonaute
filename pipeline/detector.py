"""D?tection : ?crit page.json, mask.png et un crop par r?gion."""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

from config import ROOT, PipelineConfig
from mask_utils import harden_mask
from schemas import Page, Region, atomic_write_bytes, region_id, save_page, sha256_file

CTD_DIR = ROOT / "vendor" / "comic-text-detector"
_detectors: dict = {}


def _get_detector(config: PipelineConfig):
    key = (config.detector_model, config.detector_input_size)
    if key not in _detectors:
        model = config.resolve(config.detector_model)
        if not model.exists():
            raise FileNotFoundError(f"Mod?le introuvable : {model}")
        if str(CTD_DIR) not in sys.path:
            sys.path.insert(0, str(CTD_DIR))
        from inference import TextDetector

        _detectors[key] = TextDetector(
            model_path=str(model), input_size=config.detector_input_size, device="cpu"
        )
    return _detectors[key]


def _imread(path: Path) -> np.ndarray:
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Impossible de lire l'image : {path}")
    return img


def _imwrite(path: Path, img: np.ndarray) -> None:
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise OSError(f"Impossible d'encoder l'image : {path}")
    atomic_write_bytes(path, buf.tobytes())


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


def _reading_key(bbox, height: int, lang: str, ratio: float):
    band = max(1, int(height * ratio))
    center_x = (bbox[0] + bbox[2]) / 2
    return (bbox[1] // band, -center_x if lang in ("ja", "zh") else center_x)


def detect_page(
    image_path: str | Path,
    page_dir: str | Path,
    *,
    run_id: str,
    lang: str,
    config: PipelineConfig,
    detector=None,
) -> Page:
    source, page_dir = Path(image_path), Path(page_dir)
    img = _imread(source)
    height, width = img.shape[:2]
    digest = sha256_file(source)

    detector = detector or _get_detector(config)
    # refine_mode : la valeur par d?faut amont est d?j? REFINEMASK_INPAINT
    _, mask_refined, blk_list = detector(img, keep_undetected_mask=config.keep_undetected_mask)

    found: dict[str, tuple] = {}
    for blk in blk_list:
        bbox, polygons = _geometry(blk, width, height)
        if min(bbox[2] - bbox[0], bbox[3] - bbox[1]) < config.min_region_size:
            continue
        found[region_id(digest, bbox, polygons)] = (bbox, polygons, blk)

    ranked = sorted(
        found.items(),
        key=lambda kv: _reading_key(kv[1][0], height, lang, config.reading_band_ratio),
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

    _imwrite(page_dir / "mask.png", harden_mask(mask_refined, img, blk_list=blk_list))
    debug = img.copy()
    for region in regions:
        _imwrite(crop_path(page_dir, region.id), crop(img, region.text_bbox, config.crop_pad))
        x1, y1, x2, y2 = region.text_bbox
        cv2.rectangle(debug, (x1, y1), (x2, y2), (0, 200, 0), 2)
        cv2.putText(debug, str(region.order + 1), (x1 + 4, y1 + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
    _imwrite(page_dir / "debug_detected.png", debug)
    save_page(page, page_dir / "page.json")
    return page


def crop_path(page_dir: str | Path, rid: str) -> Path:
    return Path(page_dir) / "crops" / f"{rid}.png"


def crop(img: np.ndarray, bbox, pad: int) -> np.ndarray:
    x1, y1, x2, y2 = bbox
    return img[max(0, y1 - pad): y2 + pad, max(0, x1 - pad): x2 + pad]
