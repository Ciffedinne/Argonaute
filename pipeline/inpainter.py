"""Effacement : remplissage uni si le fond l'est, sinon LaMa ONNX à résolution native."""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from config import PipelineConfig
from image_io import imread, imwrite

TILE = 512  # entrée fixe de lama_fp32.onnx
RING_PX = 4
_sessions: dict = {}


def get_session(model_path: str | Path):
    key = str(model_path)
    if key not in _sessions:
        if not Path(key).exists():
            raise FileNotFoundError(f"Modèle ONNX introuvable : {key}")
        import onnxruntime as ort

        available = ort.get_available_providers()
        providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in available]
        _sessions[key] = ort.InferenceSession(key, providers=providers)
    return _sessions[key]


def _ellipse(size: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def _run_lama(session, tile_bgr: np.ndarray, tile_mask: np.ndarray) -> np.ndarray:
    """Entrée RGB 0..1 et masque 0/1 ; sortie RGB 0..255. Aucun redimensionnement."""
    rgb = tile_bgr[..., ::-1].astype(np.float32) / 255.0
    feed = {
        "image": np.ascontiguousarray(rgb.transpose(2, 0, 1))[None],
        "mask": (tile_mask > 0).astype(np.float32)[None, None],
    }
    out = session.run(None, feed)[0][0].transpose(1, 2, 0)
    return np.clip(out[..., ::-1], 0, 255).astype(np.float32)


def _flat_color(image, group, mask, tolerance: int, ratio: float):
    """Couleur médiane si l'anneau autour du groupe est uni, sinon None."""
    ring = (cv2.dilate(group, _ellipse(2 * RING_PX + 1)) > 0) & (mask == 0)
    values = image[ring].astype(np.int16)
    if len(values) < 20:
        return None
    median = np.median(values, axis=0)
    close = np.abs(values - median).max(axis=1) <= tolerance
    return median.astype(np.uint8) if close.mean() >= ratio else None


def _window(center: int, length: int) -> int:
    return max(0, min(center - TILE // 2, length - TILE))


def _inpaint_group(result, remaining, group, session, context: int, feather: int) -> None:
    """Traite un groupe par cœurs successifs ; modifie result et remaining en place."""
    height, width = group.shape
    gx, gy, gw, gh = cv2.boundingRect(group)
    core = TILE - 2 * context
    for cy in range(gy, gy + gh, core):
        for cx in range(gx, gx + gw, core):
            x2, y2 = min(cx + core, gx + gw), min(cy + core, gy + gh)
            if not np.any(group[cy:y2, cx:x2] & remaining[cy:y2, cx:x2]):
                continue
            left, top = _window((cx + x2) // 2, width), _window((cy + y2) // 2, height)
            view = (slice(top, min(top + TILE, height)), slice(left, min(left + TILE, width)))
            img, msk = result[view], remaining[view]
            h, w = msk.shape
            pad = (0, TILE - h, 0, TILE - w)
            # Le masque est réfléchi comme l'image : aucun texte ne réapparaît dans la marge.
            pred = _run_lama(
                session,
                cv2.copyMakeBorder(img, *pad, cv2.BORDER_REFLECT),
                cv2.copyMakeBorder(msk, *pad, cv2.BORDER_REFLECT),
            )[:h, :w]

            piece = np.zeros((h, w), np.uint8)
            local = (slice(cy - top, y2 - top), slice(cx - left, x2 - left))
            piece[local] = group[view][local] & msk[local]
            # alpha = 1 sur le texte, fondu uniquement vers l'extérieur
            distance = cv2.distanceTransform(255 - piece, cv2.DIST_L2, 3)
            alpha = np.clip(1 - distance / (feather + 1), 0, 1)[..., None]
            blended = img * (1 - alpha) + pred * alpha
            img[:] = np.rint(blended).astype(np.uint8)
            msk[piece > 0] = 0


def inpaint_image(
    image: np.ndarray,
    mask: np.ndarray,
    config: PipelineConfig,
    session=None,
    protect: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, int]]:
    mask = np.where(mask > 127, 255, 0).astype(np.uint8)
    if mask.shape != image.shape[:2]:
        raise ValueError("le masque et l'image n'ont pas la même taille")
    if protect is not None:
        mask[protect > 127] = 0

    result, remaining = image.copy(), mask.copy()
    stats = {"flat": 0, "lama": 0}
    count, labels = cv2.connectedComponents(cv2.dilate(mask, _ellipse(config.group_px)))
    textured = []
    for label in range(1, count):
        group = np.where((labels == label) & (mask > 0), 255, 0).astype(np.uint8)
        color = _flat_color(image, group, mask, config.flat_tolerance, config.flat_ratio)
        if color is None:
            textured.append(group)
            continue
        result[group > 0] = color  # tout le groupe, rien autour
        remaining[group > 0] = 0
        stats["flat"] += 1

    if textured:
        session = session or get_session(config.resolve(config.lama_model))
    for group in textured:
        _inpaint_group(result, remaining, group, session, config.inpaint_context, config.inpaint_feather)
        stats["lama"] += 1

    if protect is not None:
        result[protect > 127] = image[protect > 127]
    return result, stats


def inpaint_page(page_path, mask_path, output_path, *, config=None, session=None, protect_path=None):
    config = config or PipelineConfig()
    protect = imread(protect_path, cv2.IMREAD_GRAYSCALE) if protect_path else None
    result, stats = inpaint_image(
        imread(page_path), imread(mask_path, cv2.IMREAD_GRAYSCALE), config, session, protect
    )
    imwrite(output_path, result)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Nettoie une planche à partir d'un masque.")
    parser.add_argument("page")
    parser.add_argument("mask")
    parser.add_argument("output")
    parser.add_argument("--exclude", help="PNG de la taille de la page, blanc = protéger")
    parser.add_argument("--config", help="config.json d'un run")
    args = parser.parse_args()
    config = PipelineConfig.load(args.config) if args.config else None
    stats = inpaint_page(args.page, args.mask, args.output, config=config, protect_path=args.exclude)
    print(f"OK -> {args.output} ({stats['flat']} groupe(s) unis, {stats['lama']} via LaMa)")


if __name__ == "__main__":
    main()
