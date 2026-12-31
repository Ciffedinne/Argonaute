from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "pipeline") not in sys.path:
    sys.path.insert(0, str(ROOT / "pipeline"))

from inpainter import DEFAULT_ALPHA_BLUR, DEFAULT_DILATE_PX, DEFAULT_MODEL_PATH, DEFAULT_PAD, DEFAULT_THRESHOLD, inpaint_page, prepare_mask


def diagnose_mask(page_bgr: np.ndarray, mask_raw: np.ndarray, threshold: int, dilate_px: int) -> None:
    h, w = page_bgr.shape[:2]
    gray = cv2.cvtColor(page_bgr, cv2.COLOR_BGR2GRAY)
    prepared = prepare_mask(mask_raw, (h, w), threshold=threshold, dilate_px=dilate_px)

    nz_raw = int(np.count_nonzero(mask_raw > 0))
    nz_prep = int(np.count_nonzero(prepared > 0))
    dark_unmasked = int(np.count_nonzero((gray < 95) & (prepared == 0)))
    print(f"[DIAG] shape=({h},{w}) raw_nz={nz_raw} prep_nz={nz_prep} dark_unmasked_px={dark_unmasked}")


def build_side_by_side(orig: np.ndarray, mask_bin: np.ndarray, cleaned: np.ndarray) -> np.ndarray:
    mask_vis = cv2.cvtColor(mask_bin, cv2.COLOR_GRAY2BGR)
    overlay = orig.copy()
    overlay[mask_bin > 0] = (0, 0, 255)
    blend_mask = cv2.addWeighted(orig, 0.65, overlay, 0.35, 0)
    panel = np.hstack([orig, blend_mask, mask_vis, cleaned])

    labels = ["Original", "Mask overlay", "Mask dilate", "LaMa FP32 crops"]
    w = orig.shape[1]
    for i, text in enumerate(labels):
        x = i * w + 8
        cv2.putText(panel, text, (x, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(panel, text, (x, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return panel


def main() -> None:
    parser = argparse.ArgumentParser(description="Test isolé LaMa FP32 par crops locaux + comparatif.")
    parser.add_argument("--page", default="input/page_testJA.png")
    parser.add_argument("--mask", default="output/bubbles/page_testJA/mask.png")
    parser.add_argument("--model", default=str(DEFAULT_MODEL_PATH))
    parser.add_argument("--out-dir", default="output/compare")
    parser.add_argument("--threshold", type=int, default=DEFAULT_THRESHOLD)
    parser.add_argument("--dilate", type=int, default=DEFAULT_DILATE_PX)
    parser.add_argument("--pad", type=int, default=DEFAULT_PAD)
    parser.add_argument("--alpha-blur", type=int, default=DEFAULT_ALPHA_BLUR)
    args = parser.parse_args()

    page_path = Path(args.page)
    mask_path = Path(args.mask)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    orig = cv2.imread(str(page_path), cv2.IMREAD_COLOR)
    if orig is None:
        raise FileNotFoundError(f"Page introuvable : {page_path}")
    mask_raw = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask_raw is None:
        raise FileNotFoundError(f"Masque introuvable : {mask_path}")

    diagnose_mask(orig, mask_raw, threshold=args.threshold, dilate_px=args.dilate)

    cleaned_path = out_dir / f"{page_path.stem}_lama_fp32_crops.png"
    t0 = time.perf_counter()
    inpaint_page(
        page_path,
        mask_path,
        cleaned_path,
        model_path=args.model,
        threshold=args.threshold,
        dilate_px=args.dilate,
        pad=args.pad,
        alpha_blur=args.alpha_blur,
    )
    dt = time.perf_counter() - t0

    cleaned = cv2.imread(str(cleaned_path), cv2.IMREAD_COLOR)
    mask_bin = prepare_mask(mask_raw, orig.shape[:2], threshold=args.threshold, dilate_px=args.dilate)
    sbs = build_side_by_side(orig, mask_bin, cleaned)
    sbs_path = out_dir / f"{page_path.stem}_compare_sbs.png"
    cv2.imwrite(str(sbs_path), sbs)

    diff = np.abs(orig.astype(np.float32) - cleaned.astype(np.float32)).mean(axis=2)
    changed = diff > 1.0
    print(f"[DONE] {dt:.2f}s | changed_px={int(changed.sum())} | mean_diff={float(diff[changed].mean()) if changed.any() else 0.0:.2f}")
    print(f"[OUT ] {sbs_path}")


if __name__ == "__main__":
    main()
