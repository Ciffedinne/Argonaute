"""Banc d'essai : recompose en mémoire la dernière version de chaque page et compte les refus."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))

from config import PipelineConfig
from image_io import imread, imwrite
from inpainter import inpaint_image
from mask_utils import leftover_ink, supports_union
from schemas import load_page, sha256_file
from typesetter import render_page


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, default=ROOT / "output" / "runs")
    parser.add_argument("--input", type=Path, default=ROOT / "input")
    parser.add_argument("--out", type=Path, default=ROOT / "output" / "bench")
    parser.add_argument("--reclean", action="store_true", help="refaire l'effacement (utilise LaMa)")
    args = parser.parse_args()
    sources = {sha256_file(p): p for p in args.input.iterdir() if p.is_file()}
    latest = {p.parent.name: p.parent for p in sorted(args.runs.glob("*/*/page.json"))}
    args.out.mkdir(parents=True, exist_ok=True)
    totals = [0, 0]
    for name, folder in sorted(latest.items()):
        run_id = folder.parent.name
        digest = next((d for d in sources if f'"{d}"' in (folder / "page.json").read_text("utf-8-sig")), None)
        if digest is None:
            print(f"{name}: image source introuvable")
            continue
        page = load_page(folder / "page.json", run_id=run_id, source_path=sources[digest])
        config = PipelineConfig.load(folder.parent / "config.json")
        source = imread(sources[digest])
        if args.reclean:  # en mémoire seulement : le run n'est pas modifié
            shape = source.shape[:2]
            regions = [r for r in page.ordered() if r.status == "ok" and r.fr]
            erase = imread(folder / "mask.png", 0) & supports_union(regions, shape, config.support_dilate_ratio)
            erase |= leftover_ink(source, regions, shape, config.support_dilate_ratio)
            exclude_file = folder / "exclude_mask.png"
            exclude = imread(exclude_file, 0) if exclude_file.exists() else None
            cleaned, _ = inpaint_image(source, erase, config, protect=exclude)
        else:
            cleaned, erase = imread(folder / "cleaned.png"), imread(folder / "erase_mask.png", 0)
        result, done, refused = render_page(page, source, cleaned, erase, config)
        imwrite(args.out / f"{name}.png", result)
        totals[0] += len(done)
        totals[1] += len(refused)
        print(f"{name:16} placées={len(done):2}  refusées={len(refused):2}  "
              + " ".join(f"{k[:6]}:{v}" for k, v in refused.items()))
    print(f"TOTAL placées={totals[0]} refusées={totals[1]}")


if __name__ == "__main__":
    main()
