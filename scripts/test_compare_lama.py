from pathlib import Path
import argparse
import time
import cv2
import numpy as np
import onnxruntime as ort


def run_single_onnx(
    session: ort.InferenceSession,
    image_bgr: np.ndarray,
    mask_u8: np.ndarray,
    pad: int = 128,
) -> tuple[np.ndarray, float]:
    h, w = image_bgr.shape[:2]
    ys, xs = np.where(mask_u8 > 0)
    if xs.size == 0:
        return image_bgr.copy(), 0.0

    x1 = max(0, int(xs.min()) - pad)
    y1 = max(0, int(ys.min()) - pad)
    x2 = min(w, int(xs.max()) + pad)
    y2 = min(h, int(ys.max()) + pad)

    crop_img = image_bgr[y1:y2, x1:x2]
    crop_mask = (mask_u8[y1:y2, x1:x2] > 0).astype(np.float32)
    ch, cw = crop_img.shape[:2]

    inputs_meta = session.get_inputs()
    target_h = inputs_meta[0].shape[2] if isinstance(inputs_meta[0].shape[2], int) else 512
    target_w = inputs_meta[0].shape[3] if isinstance(inputs_meta[0].shape[3], int) else 512

    rgb = cv2.cvtColor(crop_img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    rgb_r = cv2.resize(rgb, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    m_r = cv2.resize(crop_mask, (target_w, target_h), interpolation=cv2.INTER_NEAREST)
    m_r = (m_r >= 0.5).astype(np.float32)

    img_tensor = np.transpose(rgb_r, (2, 0, 1))[None, ...].astype(np.float32)
    mask_tensor = m_r[None, None, ...].astype(np.float32)

    feed = {}
    for meta in inputs_meta:
        feed[meta.name] = mask_tensor if "mask" in meta.name.lower() else img_tensor

    t0 = time.perf_counter()
    pred = session.run(None, feed)[0][0]
    elapsed = time.perf_counter() - t0

    pred_rgb = np.transpose(pred, (1, 2, 0)) if pred.shape[0] == 3 else pred
    if pred_rgb.max() <= 1.5:
        pred_rgb = pred_rgb * 255.0

    pred_bgr = cv2.cvtColor(np.clip(pred_rgb, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    pred_bgr = cv2.resize(pred_bgr, (cw, ch), interpolation=cv2.INTER_LANCZOS4)

    alpha = cv2.GaussianBlur(crop_mask, (3, 3), sigmaX=0.6)[..., None]
    blended = crop_img.astype(np.float32) * (1.0 - alpha) + pred_bgr.astype(np.float32) * alpha

    out = image_bgr.copy()
    out[y1:y2, x1:x2] = np.clip(blended, 0, 255).astype(np.uint8)
    return out, elapsed


def label_banner(img: np.ndarray, text: str) -> np.ndarray:
    banner_h = 28
    canvas = np.full((img.shape[0] + banner_h, img.shape[1], 3), 24, dtype=np.uint8)
    canvas[banner_h:] = img
    cv2.putText(canvas, text, (10, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def main() -> None:
    parser = argparse.ArgumentParser(description="Comparaison isolée lama_fp32.onnx vs lama-manga.")
    parser.add_argument("--page", default="input/page_testJA.png")
    parser.add_argument("--mask", default="output/bubbles/page_testJA/mask.png")
    parser.add_argument("--model-a", default="models/lama_fp32.onnx")
    parser.add_argument("--model-b", default="models/lama_manga.onnx")
    parser.add_argument("--out-dir", default="output/compare")
    parser.add_argument("--dilate", type=int, default=2)
    parser.add_argument("--pad", type=int, default=128)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    image_bgr = cv2.imread(args.page, cv2.IMREAD_COLOR)
    mask_u8 = cv2.imread(args.mask, cv2.IMREAD_GRAYSCALE)
    if image_bgr is None or mask_u8 is None:
        raise FileNotFoundError(f"Image ou masque introuvable : {args.page} / {args.mask}")

    _, mask_bin = cv2.threshold(mask_u8, 30, 255, cv2.THRESH_BINARY)
    if args.dilate > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask_bin = cv2.dilate(mask_bin, k, iterations=args.dilate)

    providers = ["CPUExecutionProvider"]
    results = []
    for tag, model_path in [("lama_fp32", args.model_a), ("lama_manga", args.model_b)]:
        p = Path(model_path)
        if not p.exists():
            print(f"[SKIP] {tag} introuvable : {p}")
            continue

        sess = ort.InferenceSession(str(p), providers=providers)
        out_img, dt = run_single_onnx(sess, image_bgr, mask_bin, pad=args.pad)
        out_file = out_dir / f"page_testJA_{tag}.png"
        cv2.imwrite(str(out_file), out_img)
        print(f"[OK] {tag} -> {out_file} ({dt:.2f}s)")
        results.append((tag, out_img))

    panels = [label_banner(image_bgr, "Original")]
    for tag, img in results:
        panels.append(label_banner(img, tag))
    if len(panels) >= 2:
        side_by_side = np.hstack(panels)
        sbs_path = out_dir / "page_testJA_compare_sbs.png"
        cv2.imwrite(str(sbs_path), side_by_side)
        print(f"[OK] Comparaison côte à côte -> {sbs_path}")


if __name__ == "__main__":
    main()
