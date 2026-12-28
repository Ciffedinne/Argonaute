from __future__ import annotations

import argparse
import os
from pathlib import Path
import cv2
import numpy as np

try:
    import onnxruntime as ort
except Exception:  # pragma: no cover
    ort = None

_ONNX_SESSION = None
_ONNX_MODEL_PATH: Path | None = None


def _resolve_onnx_path() -> Path | None:
    env_path = os.environ.get("LAMA_ONNX_PATH")
    candidates = [
        Path(env_path) if env_path else None,
        Path("models/lama_fp32.onnx"),
        Path("models/lama.onnx"),
    ]
    for candidate in candidates:
        if candidate is not None and candidate.exists():
            return candidate
    return None


def _get_onnx_session():
    global _ONNX_SESSION, _ONNX_MODEL_PATH
    if ort is None:
        return None
    model_path = _resolve_onnx_path()
    if model_path is None:
        return None
    if _ONNX_SESSION is None or _ONNX_MODEL_PATH != model_path:
        providers = ["CPUExecutionProvider"]
        if "CUDAExecutionProvider" in ort.get_available_providers():
            providers.insert(0, "CUDAExecutionProvider")
        _ONNX_SESSION = ort.InferenceSession(str(model_path), providers=providers)
        _ONNX_MODEL_PATH = model_path
    return _ONNX_SESSION


def _touches_dark_border(
    comp: np.ndarray,
    gray: np.ndarray,
    border_margin: int = 4,
    dark_bg_thresh: float = 80.0,
) -> bool:
    h, w = gray.shape
    ys, xs = np.where(comp > 0)
    if xs.size == 0:
        return True

    near_edge = (
        xs.min() <= border_margin
        or xs.max() >= w - 1 - border_margin
        or ys.min() <= border_margin
        or ys.max() >= h - 1 - border_margin
    )
    if not near_edge:
        return False

    ring = cv2.dilate(comp, np.ones((9, 9), np.uint8), iterations=1)
    ring = cv2.bitwise_and(ring, cv2.bitwise_not(comp))
    vals = gray[ring > 0]
    return vals.size > 0 and float(np.mean(vals)) < dark_bg_thresh


def _is_solid_white_bubble_zone(
    comp: np.ndarray,
    gray: np.ndarray,
    white_thresh: float = 235.0,
    max_std: float = 18.0,
) -> bool:
    h, w = gray.shape
    ys, xs = np.where(comp > 0)
    if xs.size == 0:
        return False
    if xs.min() < int(w * 0.18) and (ys.max() - ys.min()) > int(h * 0.12):
        return False

    ring_outer = cv2.dilate(comp, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)), iterations=1)
    ring_inner = cv2.dilate(comp, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), iterations=1)
    ring = cv2.bitwise_and(ring_outer, cv2.bitwise_not(ring_inner))

    vals = gray[ring > 0]
    if vals.size < 30:
        return False

    bg_vals = vals[vals >= 200]
    if bg_vals.size < int(0.65 * vals.size):
        return False

    mean_bg = float(np.mean(bg_vals))
    std_bg = float(np.std(bg_vals))
    white_ratio = float(np.mean(vals >= white_thresh))
    return mean_bg >= white_thresh and std_bg <= max_std and white_ratio >= 0.72


def _fill_bubble_envelope(
    image: np.ndarray,
    comp: np.ndarray,
    gray: np.ndarray,
    ink_threshold: int = 195,
) -> np.ndarray:
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    envelope = cv2.morphologyEx(comp, cv2.MORPH_CLOSE, kernel, iterations=2)
    envelope = cv2.dilate(envelope, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), iterations=1)

    clear_px = (envelope > 0) & (gray >= max(ink_threshold, 205))
    if np.count_nonzero(clear_px) >= 20:
        bg_bgr = np.median(image[clear_px].astype(np.float32), axis=0)
    else:
        ring_outer = cv2.dilate(envelope, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)), iterations=1)
        ring = cv2.bitwise_and(ring_outer, cv2.bitwise_not(envelope))
        if np.any(ring > 0):
            bg_bgr = np.median(image[ring > 0].astype(np.float32), axis=0)
        else:
            return image

    mask_bool = envelope > 0
    out = image.astype(np.float32)
    out[mask_bool] = bg_bgr
    return np.clip(out, 0, 255).astype(np.uint8)


def _apply_sampled_bubble_fill(
    image: np.ndarray,
    white_mask: np.ndarray,
    labels: np.ndarray,
    num_labels: int,
    gray: np.ndarray,
) -> np.ndarray:
    if not np.any(white_mask > 0):
        return image

    out = image.copy()
    search_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
    for label_id in range(1, num_labels):
        comp = (labels == label_id).astype(np.uint8) * 255
        if not np.any(cv2.bitwise_and(white_mask, cv2.dilate(comp, search_k, iterations=1)) > 0):
            continue
        out = _fill_bubble_envelope(out, comp, gray)
    return out


def _apply_sampled_bubble_fill(
    image: np.ndarray,
    white_mask: np.ndarray,
    labels: np.ndarray,
    num_labels: int,
    gray: np.ndarray,
) -> np.ndarray:
    if not np.any(white_mask > 0):
        return image

    out = image.copy()
    search_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    for label_id in range(1, num_labels):
        comp = (labels == label_id).astype(np.uint8) * 255
        if not np.any(cv2.bitwise_and(white_mask, cv2.dilate(comp, search_k, iterations=1)) > 0):
            continue
        out = _fill_bubble_envelope(out, comp, gray)
    return out


def _apply_sampled_bubble_fill(
    image: np.ndarray,
    white_mask: np.ndarray,
    labels: np.ndarray,
    num_labels: int,
    gray: np.ndarray,
) -> np.ndarray:
    if not np.any(white_mask > 0):
        return image

    out = image.copy()
    search_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23))
    for label_id in range(1, num_labels):
        comp = (labels == label_id).astype(np.uint8) * 255
        if not np.any(cv2.bitwise_and(white_mask, cv2.dilate(comp, search_k, iterations=1)) > 0):
            continue
        out = _fill_bubble_envelope(out, comp, gray)
    return out


def _apply_sampled_bubble_fill(
    image: np.ndarray,
    white_mask: np.ndarray,
    labels: np.ndarray,
    num_labels: int,
    gray: np.ndarray,
) -> np.ndarray:
    if not np.any(white_mask > 0):
        return image

    out = image.copy()
    for label_id in range(1, num_labels):
        comp = (labels == label_id).astype(np.uint8) * 255
        if not np.any(cv2.bitwise_and(white_mask, cv2.dilate(comp, np.ones((15, 15), np.uint8), iterations=1)) > 0):
            continue
        out = _fill_bubble_envelope(out, comp, gray)
    return out


def _inpaint_texture_opencv(image_bgr: np.ndarray, mask_u8: np.ndarray, radius: int, mode: str) -> np.ndarray:
    flag = cv2.INPAINT_TELEA if mode == "telea" else cv2.INPAINT_NS
    return cv2.inpaint(image_bgr, mask_u8, inpaintRadius=radius, flags=flag)


def _inpaint_texture_onnx(image_bgr: np.ndarray, mask_u8: np.ndarray, radius: int) -> np.ndarray:
    session = _get_onnx_session()
    if session is None:
        return _inpaint_texture_opencv(image_bgr, mask_u8, radius=radius, mode="ns")

    h, w = image_bgr.shape[:2]
    ys, xs = np.where(mask_u8 > 0)
    if xs.size == 0:
        return image_bgr

    pad = 128
    x1 = max(0, int(xs.min()) - pad)
    y1 = max(0, int(ys.min()) - pad)
    x2 = min(w, int(xs.max()) + pad)
    y2 = min(h, int(ys.max()) + pad)

    crop_img = image_bgr[y1:y2, x1:x2]
    crop_mask = mask_u8[y1:y2, x1:x2]
    ch, cw = crop_img.shape[:2]

    inputs_meta = session.get_inputs()
    target_h = inputs_meta[0].shape[2] if isinstance(inputs_meta[0].shape[2], int) else 512
    target_w = inputs_meta[0].shape[3] if isinstance(inputs_meta[0].shape[3], int) else 512

    rgb = cv2.cvtColor(crop_img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    m = (crop_mask > 0).astype(np.float32)

    rgb_r = cv2.resize(rgb, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    m_r = cv2.resize(m, (target_w, target_h), interpolation=cv2.INTER_NEAREST)

    img_tensor = np.transpose(rgb_r, (2, 0, 1))[None, ...].astype(np.float32)
    mask_tensor = m_r[None, None, ...].astype(np.float32)

    feed = {}
    for meta in inputs_meta:
        name = meta.name
        if "mask" in name.lower():
            feed[name] = mask_tensor
        else:
            feed[name] = img_tensor

    pred = session.run(None, feed)[0][0]
    if pred.shape[0] == 3:
        pred_rgb = np.transpose(pred, (1, 2, 0))
    else:
        pred_rgb = pred
    if pred_rgb.max() <= 1.5:
        pred_rgb = pred_rgb * 255.0
    pred_bgr = cv2.cvtColor(np.clip(pred_rgb, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    pred_bgr = cv2.resize(pred_bgr, (cw, ch), interpolation=cv2.INTER_LANCZOS4)

    alpha = cv2.GaussianBlur(m, (5, 5), sigmaX=0.8)[..., None]
    blended_crop = crop_img.astype(np.float32) * (1.0 - alpha) + pred_bgr.astype(np.float32) * alpha

    out = image_bgr.copy()
    out[y1:y2, x1:x2] = np.clip(blended_crop, 0, 255).astype(np.uint8)
    return out


def inpaint_page(
    page_path: str | Path,
    mask_path: str | Path,
    output_path: str | Path,
    radius: int = 6,
    dilate_iterations: int = 1,
    threshold: int = 60,
    ink_threshold: int = 145,
    backend: str = "onnx",
    second_pass_cleanup: bool = False,
) -> Path:
    image = cv2.imread(str(page_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Image introuvable : {page_path}")

    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(f"Masque introuvable : {mask_path}")

    h, w = image.shape[:2]
    if mask.shape[:2] != (h, w):
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    base_mask = (mask >= threshold).astype(np.uint8) * 255
    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    base_mask = cv2.morphologyEx(base_mask, cv2.MORPH_CLOSE, close_k, iterations=1)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(base_mask, connectivity=8)

    white_mask = np.zeros((h, w), dtype=np.uint8)
    texture_mask = np.zeros((h, w), dtype=np.uint8)

    dil_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    bubble_search_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))

    for label_id in range(1, num_labels):
        _, _, _, _, area = stats[label_id]
        if area < 8:
            continue

        comp = (labels == label_id).astype(np.uint8) * 255
        if _touches_dark_border(comp, gray):
            continue

        if _is_solid_white_bubble_zone(comp, gray):
            local_zone = cv2.dilate(comp, bubble_search_k, iterations=1)
            local_ink = ((gray < ink_threshold) & (local_zone > 0)).astype(np.uint8) * 255
            letters_mask = cv2.bitwise_or(comp, local_ink)
            letters_mask = cv2.dilate(letters_mask, dil_k, iterations=1)
            white_mask = cv2.bitwise_or(white_mask, letters_mask)
        else:
            tex_comp = cv2.dilate(comp, dil_k, iterations=max(1, dilate_iterations))
            texture_mask = cv2.bitwise_or(texture_mask, tex_comp)

    texture_mask = cv2.bitwise_and(texture_mask, cv2.bitwise_not(white_mask))
    result = image.copy()

    if np.any(texture_mask > 0):
        mode = backend.lower()
        if mode == "onnx":
            result = _inpaint_texture_onnx(result, texture_mask, radius=radius)
        else:
            result = _inpaint_texture_opencv(result, texture_mask, radius=radius, mode=mode)

    result = _apply_sampled_bubble_fill(result, white_mask, labels, num_labels, gray)

    if second_pass_cleanup:
        res_gray = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY)
        if np.any(white_mask > 0):
            w_zone = cv2.dilate(white_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)), iterations=1)
            specks = ((res_gray < 235) & (w_zone > 0)).astype(np.uint8) * 255
            if np.any(specks > 0):
                result = _apply_sampled_bubble_fill(result, specks, labels, num_labels, gray)
        if np.any(texture_mask > 0):
            res_gray_t = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY)
            leftover = ((res_gray_t < 220) & (texture_mask > 0)).astype(np.uint8) * 255
            leftover = cv2.dilate(leftover, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)), iterations=2)
            if np.any(leftover > 0):
                if backend.lower() == "onnx" and _get_onnx_session() is not None:
                    result = _inpaint_texture_onnx(result, leftover, radius=radius)
                res_gray2 = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY)
                # Remplace les derniers traits d'encre hors-bulle par la texture adjacente (sans toucher au costume large)
                ink_left = ((res_gray2 < 195) & (cv2.dilate(texture_mask, np.ones((9, 9), np.uint8), iterations=1) > 0)).astype(np.uint8) * 255
                ink_left[:, : min(24, w)] = 0
                ink_left = cv2.dilate(ink_left, np.ones((5, 5), np.uint8), iterations=1)
                if np.any(ink_left > 0):
                    result = cv2.inpaint(result, ink_left, inpaintRadius=5, flags=cv2.INPAINT_TELEA)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), result)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="In-painting isol? d'une planche manga.")
    parser.add_argument("page", help="Chemin de l'image source")
    parser.add_argument("mask", help="Chemin de mask.png")
    parser.add_argument("output", help="Chemin de sortie nettoy?")
    parser.add_argument("--backend", choices=["onnx", "ns", "telea"], default="onnx")
    parser.add_argument("--threshold", type=int, default=35)
    parser.add_argument("--dilate", type=int, default=2)
    parser.add_argument("--ink-threshold", type=int, default=165)
    parser.add_argument("--second-pass", action="store_true")
    args = parser.parse_args()

    out_file = inpaint_page(
        args.page,
        args.mask,
        args.output,
        dilate_iterations=args.dilate,
        threshold=args.threshold,
        ink_threshold=args.ink_threshold,
        backend=args.backend,
        second_pass_cleanup=args.second_pass,
    )
    print(f"OK -> {out_file}")