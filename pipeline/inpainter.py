from __future__ import annotations

import argparse
import os
from pathlib import Path
import cv2
import numpy as np
import onnxruntime as ort

DEFAULT_MODEL_PATH = Path("models/lama_fp32.onnx")
DEFAULT_THRESHOLD = 35
DEFAULT_DILATE_PX = 3
DEFAULT_PAD = 96
DEFAULT_ALPHA_BLUR = 5

_SESSION: ort.InferenceSession | None = None
_SESSION_PATH: Path | None = None


def resolve_model_path(model_path: str | Path | None = None) -> Path:
    path = Path(model_path) if model_path else Path(os.environ.get("LAMA_ONNX_PATH", DEFAULT_MODEL_PATH))
    if not path.exists():
        raise FileNotFoundError(f"Modèle ONNX introuvable : {path}")
    return path


def get_session(model_path: str | Path | None = None) -> ort.InferenceSession:
    global _SESSION, _SESSION_PATH
    resolved = resolve_model_path(model_path)
    if _SESSION is None or _SESSION_PATH != resolved:
        providers = ["CPUExecutionProvider"]
        if "CUDAExecutionProvider" in ort.get_available_providers():
            providers.insert(0, "CUDAExecutionProvider")
        _SESSION = ort.InferenceSession(str(resolved), providers=providers)
        _SESSION_PATH = resolved
    return _SESSION


def prepare_mask(
    mask_gray: np.ndarray,
    target_hw: tuple[int, int],
    threshold: int = DEFAULT_THRESHOLD,
    dilate_px: int = DEFAULT_DILATE_PX,
) -> np.ndarray:
    h, w = target_hw
    if mask_gray.shape[:2] != (h, w):
        mask_gray = cv2.resize(mask_gray, (w, h), interpolation=cv2.INTER_NEAREST)

    binary = (mask_gray >= threshold).astype(np.uint8) * 255
    if dilate_px > 0:
        ksize = dilate_px * 2 + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
        binary = cv2.dilate(binary, kernel, iterations=1)
    return binary


def _run_lama_crop(
    session: ort.InferenceSession,
    crop_bgr: np.ndarray,
    crop_mask: np.ndarray,
) -> np.ndarray:
    ch, cw = crop_bgr.shape[:2]
    inputs_meta = session.get_inputs()
    in_h = inputs_meta[0].shape[2] if len(inputs_meta[0].shape) == 4 and isinstance(inputs_meta[0].shape[2], int) else 512
    in_w = inputs_meta[0].shape[3] if len(inputs_meta[0].shape) == 4 and isinstance(inputs_meta[0].shape[3], int) else 512

    # Padding miroir carré pour conserver les proportions et éviter les bords noirs
    side = max(ch, cw)
    pad_b = side - ch
    pad_r = side - cw
    sq_bgr = cv2.copyMakeBorder(crop_bgr, 0, pad_b, 0, pad_r, borderType=cv2.BORDER_REFLECT_101)
    sq_mask = cv2.copyMakeBorder(crop_mask, 0, pad_b, 0, pad_r, borderType=cv2.BORDER_CONSTANT, value=0)

    rgb = cv2.cvtColor(sq_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    mask_bin = (sq_mask > 0).astype(np.float32)

    rgb_r = cv2.resize(rgb, (in_w, in_h), interpolation=cv2.INTER_LINEAR)
    mask_r = cv2.resize(mask_bin, (in_w, in_h), interpolation=cv2.INTER_NEAREST)
    mask_r = (mask_r >= 0.5).astype(np.float32)

    img_t = np.transpose(rgb_r, (2, 0, 1))[None, ...].astype(np.float32)
    mask_t = mask_r[None, None, ...].astype(np.float32)

    feed = {}
    for meta in inputs_meta:
        if "mask" in meta.name.lower():
            feed[meta.name] = mask_t
        else:
            feed[meta.name] = img_t

    pred = session.run(None, feed)[0][0]
    if pred.ndim == 3 and pred.shape[0] == 3:
        pred_rgb = np.transpose(pred, (1, 2, 0))
    else:
        pred_rgb = pred

    if float(np.max(pred_rgb)) <= 1.5:
        pred_rgb = pred_rgb * 255.0

    pred_bgr = cv2.cvtColor(np.clip(pred_rgb, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    pred_sq = cv2.resize(pred_bgr, (side, side), interpolation=cv2.INTER_LANCZOS4)
    return pred_sq[:ch, :cw]


def inpaint_page(
    page_path: str | Path,
    mask_path: str | Path,
    output_path: str | Path,
    *,
    model_path: str | Path | None = None,
    threshold: int = DEFAULT_THRESHOLD,
    dilate_px: int = DEFAULT_DILATE_PX,
    pad: int = DEFAULT_PAD,
    alpha_blur: int = DEFAULT_ALPHA_BLUR,
    merge_dist_px: int = 24,
) -> Path:
    """Inpainting ONNX unique par crops locaux paddés autour des composantes du masque."""
    image = cv2.imread(str(page_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Image introuvable : {page_path}")

    mask_raw = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask_raw is None:
        raise FileNotFoundError(f"Masque introuvable : {mask_path}")

    h, w = image.shape[:2]
    mask = prepare_mask(mask_raw, (h, w), threshold=threshold, dilate_px=dilate_px)
    if not np.any(mask > 0):
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), image)
        return out

    session = get_session(model_path)

    # Regroupe les composantes proches pour éviter les coutures multiples sur une même bulle
    merge_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (merge_dist_px, merge_dist_px))
    merged = cv2.dilate(mask, merge_k, iterations=1)
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(merged, connectivity=8)

    accum_rgb = np.zeros((h, w, 3), dtype=np.float32)
    accum_w = np.zeros((h, w, 1), dtype=np.float32)

    blur_k = alpha_blur if alpha_blur % 2 == 1 else alpha_blur + 1

    for label_id in range(1, num_labels):
        bx, by, bw, bh, area = stats[label_id]
        if area < 4:
            continue

        local_pad = max(pad, int(max(bw, bh) * 0.5))
        x1 = max(0, bx - local_pad)
        y1 = max(0, by - local_pad)
        x2 = min(w, bx + bw + local_pad)
        y2 = min(h, by + bh + local_pad)

        crop_mask = mask[y1:y2, x1:x2]
        if not np.any(crop_mask > 0):
            continue

        crop_bgr = image[y1:y2, x1:x2]
        pred_bgr = _run_lama_crop(session, crop_bgr, crop_mask).astype(np.float32)

        alpha = (crop_mask > 0).astype(np.float32)
        if blur_k >= 3:
            alpha = cv2.GaussianBlur(alpha, (blur_k, blur_k), sigmaX=0.9)
        alpha = np.clip(alpha, 0.0, 1.0)[..., None]

        accum_rgb[y1:y2, x1:x2] += pred_bgr * alpha
        accum_w[y1:y2, x1:x2] += alpha

    result = image.astype(np.float32)
    active = accum_w[..., 0] > 1e-4
    if np.any(active):
        blended = accum_rgb[active] / np.maximum(accum_w[active], 1e-4)
        orig = result[active]
        a = np.clip(accum_w[active], 0.0, 1.0)
        result[active] = orig * (1.0 - a) + blended * a

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), np.clip(result, 0, 255).astype(np.uint8))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Inpainting manga via models/lama_fp32.onnx (crops locaux).")
    parser.add_argument("page")
    parser.add_argument("mask")
    parser.add_argument("output")
    parser.add_argument("--model", default=str(DEFAULT_MODEL_PATH))
    parser.add_argument("--threshold", type=int, default=DEFAULT_THRESHOLD)
    parser.add_argument("--dilate", type=int, default=DEFAULT_DILATE_PX)
    parser.add_argument("--pad", type=int, default=DEFAULT_PAD)
    parser.add_argument("--alpha-blur", type=int, default=DEFAULT_ALPHA_BLUR)
    args = parser.parse_args()

    out = inpaint_page(
        args.page,
        args.mask,
        args.output,
        model_path=args.model,
        threshold=args.threshold,
        dilate_px=args.dilate,
        pad=args.pad,
        alpha_blur=args.alpha_blur,
    )
    print(f"OK -> {out}")


if __name__ == "__main__":
    main()
